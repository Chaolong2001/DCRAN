"""DCRAN model training and bearing fault detection."""
import argparse
import json
import math
import os
from pathlib import Path

from .data import inventory


def setup(seed, device, threads):
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    if device == "gpu" and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("TensorFlow does not see an available GPU. See README.md.")
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def validate(config):
    length = config["length"]
    train, online = config["training"], config["online"]
    if set(config["model"]) != {"gamma"}:
        raise ValueError("The model section accepts only the FBSM coefficient, gamma.")
    if length < 32 or any(train[k] <= 0 for k in ("epochs", "batch_size", "initial_lr", "final_lr")):
        raise ValueError("Invalid waveform width or training schedule.")
    if not 0 < train["nu"] <= 1 or not 0 <= train["ema"] < 1:
        raise ValueError("nu must be in (0, 1] and EMA must be in [0, 1).")
    if (any(not math.isfinite(train[k]) or train[k] <= 0
            for k in ("byol_weight", "mmd_weight", "ha_weight"))
            or not math.isfinite(config["model"]["gamma"]) or config["model"]["gamma"] <= 0):
        raise ValueError("Invalid loss or attention coefficient.")
    if (online["epochs"] < 1 or online["batch_size"] < 1 or online["calibration_size"] < 2
            or online["lr"] <= 0 or online["kl_weight"] < 0
            or not 0 <= online["q_in"] < online["q_out"] <= 1):
        raise ValueError("Invalid online settings.")
    if not 0 <= config["alarm"]["threshold"] <= 1 or config["alarm"]["consecutive"] < 1:
        raise ValueError("Invalid alarm settings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/mat"))
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Validate locally provided MAT schemas.")
    prepare.add_argument("--task", action="append",
                         help="Check evaluation data for this task. Repeat for multiple tasks.")
    train = commands.add_parser("train", help="Train and save a final-epoch checkpoint.")
    evaluate = commands.add_parser("evaluate", help="Calibrate the head and replay a task.")
    for command in (train, evaluate):
        command.add_argument("--output", type=Path, required=True, help="New run directory.")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
        command.add_argument("--threads", type=int, default=4)
    evaluate.add_argument("--task", required=True)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        validate(config)
        if args.command == "prepare":
            specs = ([config["tasks"][task]["file"] for task in args.task]
                     if args.task else config["source"] + config["target"])
            inventory(args.data_root, specs, config["length"])
            return
        if args.command == "evaluate" and args.task not in config["tasks"]:
            raise ValueError(f"Unknown task {args.task}.")
        setup(args.seed, args.device, args.threads)
        if args.command == "train":
            from .train import train as run_train
            args.output.mkdir(parents=True, exist_ok=False)
            run_train(config, args.data_root, args.output, args.seed)
        else:
            from .evaluate import evaluate as run_eval
            args.output.mkdir(parents=True, exist_ok=False)
            run_eval(config, args.task, args.data_root, args.checkpoint, args.output, args.seed)
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
