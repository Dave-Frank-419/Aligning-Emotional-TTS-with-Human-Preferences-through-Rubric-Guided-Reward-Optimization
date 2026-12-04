#!/usr/bin/env bash
# Submit the two dependent executions of the frozen long word-emphasis launcher.
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^[[:alnum:]][[:alnum:]_-]*$ || $2 != 13500 ]]; then
    echo "Usage: bash cluster/emphasis_dpo_submit.sh RUN_NAME 13500" >&2
    exit 2
fi
launcher=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/emphasis_dpo.sh
if [[ ! -r $launcher ]]; then
    echo "Missing the reviewed emphasis_dpo.sh in the same cluster folder" >&2
    exit 2
fi
wanted=22a64615748448cca9ddbec392bf078a5d86773228d9c8f3d832d00da33e6238
actual=$(sha256sum -- "$launcher")
if [[ ${actual%% *} != "$wanted" ]]; then
    echo "Different emphasis_dpo.sh; expected SHA-256 $wanted" >&2
    exit 2
fi
parse_id() {
    # With one cluster --parsable returns an integer, optionally followed by ;cluster.
    if [[ $1 =~ ^([1-9][0-9]*)(\;[[:alnum:]_.-]+)?$ ]]; then
        printf '%s\n' "${BASH_REMATCH[1]}"
    else
        return 2
    fi
}
first_raw=$(sbatch --parsable "$launcher" long "$1" "$2")
if ! first=$(parse_id "$first_raw"); then
    printf 'Unknown response to first submission: %s. Verify squeue before resubmitting.\n' "$first_raw" >&2
    exit 2
fi
printf 'First job %s for %s at target %s\n' "$first" "$1" "$2"
second_args=(--parsable "--dependency=afternotok:$first" --kill-on-invalid-dep=yes "$launcher" long "$1" "$2")
if ! second_raw=$(sbatch "${second_args[@]}"); then
    printf 'Continuation submission failed. First job %s may already be running. Check squeue/sacct. If continuation is absent, submit only:\n  sbatch' "$first" >&2
    printf ' %q' "${second_args[@]}" >&2
    printf '\n' >&2
    exit 1
fi
if ! second=$(parse_id "$second_raw"); then
    printf 'Unknown response to second submission: %s. First job: %s. Inspect squeue/sacct before retrying.\n' "$second_raw" "$first" >&2
    exit 2
fi
printf 'Conditional continuation %s after unsuccessful end of %s\n' "$second" "$first"
printf "squeue -j %s,%s -o '%%i %%T %%M %%l %%R'\n" "$first" "$second"
printf 'sacct -j %s,%s --format=JobID,State,ExitCode,Elapsed,Timelimit\n' "$first" "$second"
