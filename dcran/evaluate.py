"""Calibrate a frozen encoder on a healthy prefix and score the later stream."""
import csv
import json

import numpy as np
import tensorflow as tf

from . import loss
from .data import input_hashes, load_spec, normalize, sha256, write_json
from .model import Encoder, VariationalHead
from .risk import alarms, ecdf_risk, ring
from .train import embed, update


def evaluate(config, task, root, checkpoint, output, seed):
    o = config["online"]
    e = config["tasks"][task]
    state = json.loads((checkpoint / "manifest.json").read_text(encoding="utf-8"))
    previous = state["config"]
    keys = ("length", "source", "target", "training")
    previous_model = {"fir": True, "attention": True, **previous["model"]}
    current_model = {"fir": True, "attention": True, **config["model"]}
    if previous_model != current_model or any(previous[key] != config[key] for key in keys):
        raise ValueError("Checkpoint and config disagree on the model or offline training settings.")
    for name, expected in state["artifacts"].items():
        if sha256(checkpoint / name) != expected:
            raise ValueError(f"Checkpoint checksum mismatch: {name}")
    with np.load(checkpoint / "offline_state.npz") as normalization:
        raw = load_spec(root, e["file"], config["length"])
        n = o["calibration_size"]
        if not 2 <= n < len(raw) or not n < e["fpf_1based"] <= len(raw):
            raise ValueError("Calibration and FPF must fit the original chronological sequence.")
        test = normalize(raw, normalization["mean"], normalization["std"])
    encoder = Encoder(config["model"])
    encoder(tf.zeros((1, config["length"], 1)), training=False)
    encoder.load_weights(str(checkpoint / "encoder.weights.h5"))
    encoder.trainable = False

    calibration_features = embed(encoder, test[:n])
    head = VariationalHead()
    head(calibration_features[:1])
    opt = tf.keras.optimizers.Adam(o["lr"])

    @tf.function
    def fine_tune(features, center):
        with tf.GradientTape() as tape:
            mu, variance = head(features)
            compact = tf.reduce_mean(loss.squared_distance(mu, center))
            objective = compact + o["kl_weight"] * loss.kl(mu, variance)
        update(tape, objective, head.trainable_variables, opt)
        return objective

    rng = np.random.default_rng(seed)
    with (output / "online_loss.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "loss"])
        for epoch in range(o["epochs"]):
            mu, _ = head(calibration_features)
            center = tf.reduce_mean(mu, axis=0)
            order = rng.permutation(n)
            bs = o["batch_size"]
            losses = [(float(fine_tune(calibration_features[group], center)), len(group))
                      for group in (order[i:i + bs] for i in range(0, n, bs))]
            means, sizes = zip(*losses)
            writer.writerow([epoch + 1, float(np.average(means, weights=sizes))])

    mu, _ = head(calibration_features)
    calibration_mu = mu.numpy()
    center = calibration_mu.mean(axis=0)
    ordered, inner, outer = ring(np.linalg.norm(calibration_mu - center, axis=1),
                                 o["q_in"], o["q_out"])
    scores, attention = [], []
    end = len(test)
    for i in range(n, end, 100):
        features, weights = encoder(test[i:min(i + 100, end), :, None], training=False)
        mu, _ = head(features)
        scores.append(np.linalg.norm(mu.numpy() - center, axis=1))
        attention.append(weights.numpy())
    distances = np.concatenate(scores)
    band_weights = np.concatenate(attention)
    risk = ecdf_risk(distances, ordered, inner, outer)
    metrics = alarms(risk, n + 1, **config["alarm"], fpf=e["fpf_1based"],
                     interval=e["sample_interval_seconds"])
    with (output / "risk_trace.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_1based", "distance", "risk", "attention_low", "attention_mid", "attention_high"])
        writer.writerows((i, d, p, *a) for i, d, p, a in
                         zip(range(n + 1, end + 1), distances, risk, band_weights))
    head.save_weights(str(output / "variational_head.weights.h5"))
    np.savez(output / "calibration.npz", center=center, reference=ordered,
             radius_inner=inner, radius_outer=outer)
    write_json(output / "metrics.json", metrics)
    write_json(output / "manifest.json", {
        "config": config, "task": task, "seed": seed, "tensorflow": tf.__version__,
        "evaluated_samples": end - n,
        "checkpoint_manifest_sha256": sha256(checkpoint / "manifest.json"),
        "inputs": input_hashes(root, [e["file"]]),
    })
    print(f"{task}: {end - n} evaluated samples; warning at {metrics['warning_location']}")
