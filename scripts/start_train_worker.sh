#!/bin/sh

if [[ -z "${JOB_WEIGHT_PATHS:-}" && -z "${JOB_SAVE_NAMES:-}" ]]; then
    exec bash scripts/train.sh
fi

if [[ ! "${JOB_COMPLETION_INDEX:-}" =~ ^[0-9]+$ ]]; then
    printf 'JOB_COMPLETION_INDEX must be a non-negative integer.\n' >&2
    exit 2
fi

completion_index=$((10#$JOB_COMPLETION_INDEX))

select_indexed_value() {
    local variable="$1"
    local values="$2"

    if [[ "$values" == ,* || "$values" == *, || "$values" == *,,* ]]; then
        printf '%s must not contain empty values.\n' "$variable" >&2
        return 2
    fi

    local entries=()
    IFS=',' read -r -a entries <<< "$values"
    if (( completion_index >= ${#entries[@]} )); then
        printf 'JOB_COMPLETION_INDEX %s is outside the %s values in %s.\n' \
            "$JOB_COMPLETION_INDEX" "${#entries[@]}" "$variable" >&2
        return 2
    fi

    printf '%s' "${entries[$completion_index]}"
}

if [[ -n "${JOB_WEIGHT_PATHS:-}" ]]; then
    weight_path="$(select_indexed_value JOB_WEIGHT_PATHS "$JOB_WEIGHT_PATHS")"
    export H_MODEL_PATH="$weight_path"
    export GF_MODEL_PATH="$weight_path"
fi

if [[ -n "${JOB_SAVE_NAMES:-}" ]]; then
    export SAVE_NAME="$(select_indexed_value JOB_SAVE_NAMES "$JOB_SAVE_NAMES")"
fi

exec bash scripts/train.sh