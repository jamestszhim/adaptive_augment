#!/usr/bin/env bash

if (($# > 0)); then
    printf 'Configure training with environment variables; this script takes no arguments.\n' >&2
    exit 2
fi

args=()

add_setting() {
    local option="$1"
    local variable="$2"
    local value="${!variable-}"
    if [[ -n "$value" ]]; then
        args+=("$option" "$value")
    fi
}

add_boolean_flag() {
    local variable="$1"
    local option="$2"
    local value="${!variable-}"

    case "${value,,}" in
        true|1|yes|y)
            args+=("$option")
            ;;
        false|0|no|n|"")
            ;;
        *)
            printf 'Invalid boolean value for %s: %s\n' "$variable" "$value" >&2
            exit 2
            ;;
    esac
}

add_setting --dataroot DATA_ROOT
add_setting --dataset DATASET
add_setting --train_portion TRAIN_PORTION
add_setting --batch_size BATCH_SIZE
add_setting --num_workers NUM_WORKERS
add_setting --learning_rate LEARNING_RATE
add_setting --learning_rate_min MIN_LEARNING_RATE
add_setting --momentum MOMENTUM
add_setting --weight_decay WEIGHT_DECAY
add_setting --grad_clip GRAD_CLIP
add_setting --use_cuda USE_CUDA
add_setting --gpu GPU
add_setting --model_name MODEL_NAME
add_setting --model_path MODEL_PATH
add_setting --cutout_length CUTOUT_LENGTH
add_setting --drop_path_prob DROP_PATH_PROB
add_setting --epochs EPOCHS
add_setting --report_freq REPORT_FREQ
add_setting --save SAVE_NAME
add_setting --seed SEED
add_setting --search_dataset SEARCH_DATASET
add_setting --gf_model_name GF_MODEL_NAME
add_setting --gf_model_path GF_MODEL_PATH
add_setting --h_model_path H_MODEL_PATH
add_setting --k_ops K_OPS
add_setting --delta DELTA
add_setting --temperature TEMPERATURE
add_setting --n_proj_layer N_PROJ_LAYER
add_setting --n_proj_hidden N_PROJ_HIDDEN
add_setting --restore_path RESTORE_PATH
add_boolean_flag CUTOUT --cutout
add_boolean_flag USE_PARALLEL --use_parallel
add_boolean_flag RESTORE --restore

exec python -u ada_aug/train.py "${args[@]}"
