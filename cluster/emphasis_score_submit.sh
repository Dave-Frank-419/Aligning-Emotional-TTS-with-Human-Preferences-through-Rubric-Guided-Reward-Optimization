#!/usr/bin/env bash
# Submit the measurement and numeric return once. Author runs this from the cluster login shell.
set -euo pipefail
export LC_ALL=C
if (( $# < 1 || $# > 3 )); then
  echo "Usage: bash thesis/cluster/emphasis_score_submit.sh ARCHIVE_SHA256 [POOL_JOB_ID [2|unlimited]]" >&2
  exit 2
fi
archive_sha=$1
pool_job=${2:-147802}
cap=${3:-2}
[[ $archive_sha =~ ^[[:xdigit:]]{64}$ && $pool_job =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid archive SHA-256 or pool job ID' >&2; exit 2; }
[[ $cap == 2 || $cap == unlimited ]] || { echo 'GPU cap must be 2 or unlimited' >&2; exit 2; }
cd /data/chi-gpu1/ge96xah/f5tts
nas=/nas/student/DavidFrank/f5tts
config="$nas/emphasis_measurement_inputs/config_parent.json"
archive="$nas/emphasis_score_inputs.tar.gz"
measure=thesis/cluster/emphasis_score.sh
setup_script=thesis/cluster/emphasis_score_setup.sh
if listing=$(squeue -h -j "$pool_job" -o '%A' 2>&1); then
  # The job-specific query can return no rows after an array has expired.
  if [[ -n ${listing//[[:space:]]/} ]]; then pool_active=yes; else pool_active=no; fi
else
  case "$listing" in
    *"Invalid job id"*|*"Invalid job ID"*) pool_active=no ;;
    *) printf 'Could not query Slurm: %s\n' "$listing" >&2; exit 2 ;;
  esac
fi
declare -A wide previous device deps lane
declare -A long_shards=([audiojev]=2 [words]=2)
if [[ $cap == unlimited ]]; then
  long_shards[audiojev]=4
  long_shards[words]=6
fi
declare -a labels ids long_ends export_ends
labels=(); ids=(); long_ends=(); export_ends=()
submit() {
  local name=$1 logical=$2 track=$3 output rule args=()
  shift 3
  rule=""
  [[ -z $logical ]] || rule="afterok:$logical"
  if [[ $track != cpu ]]; then
    args+=(--gres=gpu:rtx4000:1)
    if [[ $cap == 2 && -n ${previous[$track]:-} ]]; then rule="${rule:+$rule,}afterany:${previous[$track]}"; fi
    # Cancel an impossible descendant so an independent later GPU job can leave its lane.
    args+=(--kill-on-invalid-dep=yes)
  fi
  [[ -z $rule ]] || args+=("--dependency=$rule")
  output=$(sbatch --parsable --job-name="$name" "${args[@]}" "$@") || return
  JOB=${output%%;*}
  [[ $JOB =~ ^[1-9][0-9]*$ ]] || { printf 'Invalid sbatch result for %s: %s\n' "$name" "$output" >&2; return 2; }
  labels+=("$name"); ids+=("$JOB"); deps[$name]=$rule; lane[$name]=$track
  if [[ $track != cpu ]]; then previous[$track]=$JOB; device[$name]='rtx4000'; else device[$name]='cpu'; fi
  printf 'Submitted %-23s %s\n' "$name" "$JOB" >&2
}
submit score_setup '' cpu "$setup_script" "$archive" "$archive_sha"
setup=$JOB
pool_dep=$setup
[[ $pool_active == no ]] || pool_dep="$setup:$pool_job"
submit pool_replay "$pool_dep" cpu "$measure" "$config" replay
replay=$JOB
submit parent_check "$replay" cpu "$measure" "$config" check
submit parent_render "$JOB" render_and_scorers "$measure" "$config" render
render=$JOB
for stage in audiojev detector whisper wavlm acoustics words; do
  case "$stage" in
    audiojev) track=audiojev ;;
    detector|whisper|wavlm) track=render_and_scorers ;;
    *) track=cpu ;;
  esac
  submit "wide_$stage" "$replay" "$track" "$measure" "$config" "$stage" wide
  wide[$stage]=$JOB
  count=${long_shards[$stage]:-1}
  for ((part=1;part<=count;part++)); do
    submit "long_${stage}_$part" "${wide[$stage]}" "$track" "$measure" "$config" "$stage" long "$part" "$count"
    long_ends+=("$JOB")
  done
  if [[ $stage != words ]]; then
    submit "parent_$stage" "$render:${wide[$stage]}" "$track" "$measure" "$config" "$stage" export
    export_ends+=("$JOB")
  fi
done
needed=$(IFS=:; printf '%s' "${long_ends[*]}:${export_ends[*]}")
submit pack_return "$needed" cpu "$measure" "$config" pack-return
printf '\n%-23s %-12s %-9s %-20s %s\n' NAME JOBID DEVICE LANE DEPENDENCY
for ((i=0;i<${#ids[@]};i++)); do
  n=${labels[$i]}
  printf '%-23s %-12s %-9s %-20s %s\n' "$n" "${ids[$i]}" "${device[$n]}" "${lane[$n]}" "${deps[$n]:-none}"
done
printf 'Pool array %s present in squeue: %s. Replay verifies all 17,280 clips.\n' "$pool_job" "$pool_active"
printf 'GPU cap %s. Estimated card hours: AudioJev lane 2.77–3.25, render and other scorers 2.25–2.40; queue and I/O extra.\n' "$cap"
printf 'A failed listed array task prevents replay; see its reason (DependencyNeverSatisfied).\n'
printf '\nRecovery after fixing an instrument environment or weight (repeat only the failed instrument):\n'
printf 'Wait until the independent instruments and, for an export, parent_render have completed successfully.\n'
printf 'The invalid wide dependants may be cancelled automatically; remaining descendants and pack_return can show DependencyNeverSatisfied.\n'
printf 'Each following scancel line selects only pending jobs in that instrument family with that exact reason. Run only the matching block.\n'
for failed_stage in audiojev detector whisper wavlm acoustics words; do
  repair_device=""; repair_count=${long_shards[$failed_stage]:-1}; bad_ids=""; command=""
  case "$failed_stage" in audiojev|whisper|wavlm|detector) repair_device=" --gres=gpu:rtx4000:1";; esac
  for ((i=0;i<${#ids[@]};i++)); do
    case "${labels[$i]}" in
      long_"${failed_stage}"_*|parent_"${failed_stage}"|pack_return)
        bad_ids="${bad_ids:+$bad_ids,}${ids[$i]}" ;;
    esac
  done
  for ((part=1;part<=repair_count;part++)); do
    command="${command:+$command && }bash $measure $config $failed_stage long $part $repair_count"
  done
  if [[ $failed_stage != words ]]; then command="$command && bash $measure $config $failed_stage export"; fi
  printf '\n# Recovery for %s; run from /data/chi-gpu1/ge96xah/f5tts\n' "$failed_stage"
  selector='index(ids, "," $1 ",") && $2 == "DependencyNeverSatisfied" {print $1}'
  printf "squeue -h -u \"\$USER\" -t PD -o '%%i %%r' | awk -v ids=',%s,' '%s' | xargs -r scancel\n" "$bad_ids" "$selector"
  printf 'wide_fix=$(sbatch --parsable%s --job-name=repeat_wide_%s %s %s %s wide)\n' "$repair_device" "$failed_stage" "$measure" "$config" "$failed_stage"
  printf 'rest_fix=$(sbatch --parsable%s --dependency=afterok:${wide_fix%%%%;*} --kill-on-invalid-dep=yes --job-name=repeat_rest_%s --partition=students --time=10:00:00 --mem=32G --cpus-per-task=1 --chdir=/data/chi-gpu1/ge96xah/f5tts --output=/nas/student/DavidFrank/f5tts/logs/%%x_%%j.out --wrap=%q)\n' "$repair_device" "$failed_stage" "$command"
  printf 'sbatch --job-name=repeat_pack --dependency=afterok:${rest_fix%%%%;*} --kill-on-invalid-dep=yes %s %s pack-return\n' "$measure" "$config"
done

printf 'Inspect again: squeue -u "$USER" -o "%%12i %%.26j %%.12T %%R"\n'
squeue -u "$USER" -o '%12i %.26j %.12T %R'
