import os
import subprocess
import sys


def read_setting(name, convert=str):
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    try:
        return convert(value)
    except ValueError as exc:
        raise ValueError(f"Invalid value for {name}: {value!r}") from exc


def read_bool(value):
    value = value.strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise ValueError(f"Expected a boolean value, got {value!r}; use true or false")


def main():
    settings = [
        ("--dataroot", "DATA_ROOT", str),
        ("--dataset", "DATASET", str),
        ("--batch_size", "BATCH_SIZE", int),
        ("--learning_rate", "LEARNING_RATE", float),
        ("--learning_rate_min", "MIN_LEARNING_RATE", float),
        ("--momentum", "MOMENTUM", float),
        ("--weight_decay", "WEIGHT_DECAY", float),
        ("--report_freq", "REPORT_FREQ", float),
        ("--gpu", "GPU", int),
        ("--epochs", "EPOCHS", int),
        ("--save", "SAVE_NAME", str),
        ("--seed", "SEED", int),
        ("--grad_clip", "GRAD_CLIP", float),
        ("--train_portion", "TRAIN_PORTION", float),
        ("--proj_learning_rate", "PROJ_LEARNING_RATE", float),
        ("--proj_weight_decay", "PROJ_WEIGHT_DECAY", float),
        ("--cutout_length", "CUTOUT_LENGTH", int),
        ("--model_name", "MODEL_NAME", str),
        ("--num_workers", "NUM_WORKERS", int),
        ("--k_ops", "K_OPS", int),
        ("--temperature", "TEMPERATURE", float),
        ("--search_freq", "SEARCH_FREQ", float),
        ("--n_proj_layer", "N_PROJ_LAYER", int),
        ("--gradient_estimation", "GRADIENT_ESTIMATION", str),
        ("--use_cuda", "USE_CUDA", read_bool),
    ]
    command = [sys.executable, "ada_aug/search.py"]
    for argument, variable, convert in settings:
        value = read_setting(variable, convert)
        if value is not None:
            command.extend((argument, str(value)))

    cutout = read_setting("CUTOUT", read_bool)
    if cutout:
        command.append("--cutout")
    use_parallel = read_setting("USE_PARALLEL", read_bool)
    if use_parallel:
        command.append("--use_parallel")

    subprocess.run(command, check=True)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        sys.exit(str(exc))
