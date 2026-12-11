"""Offline alternating optimization with a final-epoch checkpoint."""
import csv
import math

import numpy as np
import tensorflow as tf

from . import loss
from .data import input_hashes, offline_data, sha256, write_json
from .model import Encoder, projection


def embed(encoder, matrix, batch_size=100):
    return np.concatenate([
        encoder(matrix[i:i + batch_size, :, None], training=False)[0].numpy()
        for i in range(0, len(matrix), batch_size)
    ])


def update(tape, objective, parameters, optimizer):
    tf.debugging.assert_all_finite(objective, "Nonfinite objective")
    gradients = tape.gradient(objective, parameters)
    for gradient in gradients:
        tf.debugging.assert_all_finite(gradient, "Nonfinite gradient")
    optimizer.apply_gradients(zip(gradients, parameters))


def train(config, root, output, seed):
    t = config["training"]
    source, target, mean, std = offline_data(root, config)
    size = t["batch_size"]
    if size < 2 or len(source) % size or len(target) % size:
        raise ValueError("Batch size must divide both offline domain sizes and be at least 2.")
    encoder = Encoder(config["model"])
    target_encoder = Encoder(config["model"])
    online_head, predictor = projection("online_projection"), projection("predictor")
    target_head = projection("target_projection")
    sample = tf.zeros((2, config["length"], 1))
    online_head(encoder(sample)[0])
    predictor(online_head(encoder(sample)[0]))
    target_head(target_encoder(sample)[0])
    target_encoder.set_weights(encoder.get_weights())
    target_head.set_weights(online_head.get_weights())

    # A positive start avoids the stationary radius gradient at R=0.
    def summarize(matrix):
        features = embed(encoder, matrix)
        center = features.mean(axis=0)
        radii = np.linalg.norm(features - center, axis=1)
        return center, float(np.quantile(radii, 1 - t["nu"]))

    _, start_s = summarize(source)
    _, start_t = summarize(target)
    r_s = tf.Variable(max(start_s, 1e-6), dtype=tf.float32, name="source_radius")
    r_t = tf.Variable(max(start_t, 1e-6), dtype=tf.float32, name="target_radius")
    head_parameters = online_head.trainable_variables + predictor.trainable_variables
    rule_parameters = encoder.trainable_variables + [r_s, r_t]
    head_opt = tf.keras.optimizers.SGD(t["initial_lr"])
    rule_opt = tf.keras.optimizers.SGD(t["initial_lr"])
    ema_pairs = list(zip(encoder.weights, target_encoder.weights))
    ema_pairs += list(zip(online_head.weights, target_head.weights))

    def consistency(fa, fb, za, zb, training):
        pa = predictor(online_head(fa, training=training), training=training)
        pb = predictor(online_head(fb, training=training), training=training)
        return (loss.byol(pa[:size], zb[:size]) + loss.byol(pb[:size], za[:size])
                + loss.byol(pa[size:], zb[size:]) + loss.byol(pb[size:], za[size:])) / 4

    @tf.function
    def step(s, u):
        clean = tf.concat([s, u], axis=0)[..., None]
        a, b = data_augment(clean), data_augment(clean)
        # Phase 1 keeps the backbone and its BatchNorm state fixed.
        with tf.GradientTape() as tape:
            fa, fb = encoder(a, training=False)[0], encoder(b, training=False)[0]
            za = target_head(target_encoder(a, training=False)[0], training=False)
            zb = target_head(target_encoder(b, training=False)[0], training=False)
            head_loss = consistency(fa, fb, za, zb, training=True)
        update(tape, head_loss, head_parameters, head_opt)
        for online, target_weight in ema_pairs:
            target_weight.assign(t["ema"] * target_weight + (1 - t["ema"]) * online)
        za = target_head(target_encoder(a, training=False)[0], training=False)
        zb = target_head(target_encoder(b, training=False)[0], training=False)

        # Phase 2 trains the backbone and radii. Projection and predictor
        # participate in the forward calculation with fixed BatchNorm state.
        with tf.GradientTape() as tape:
            features = encoder(clean, training=True)[0]
            fs, fu = features[:size], features[size:]
            cs, cu = tf.reduce_mean(fs, axis=0), tf.reduce_mean(fu, axis=0)
            compact = loss.svdd(fs, tf.stop_gradient(cs), r_s, t["nu"])
            compact += loss.svdd(fu, tf.stop_gradient(cu), r_t, t["nu"])
            adapt = loss.alignment(cs, cu, r_s, r_t)
            fa, fb = encoder(a, training=True)[0], encoder(b, training=True)[0]
            mmd = loss.linear_mmd(fa[:size], fa[size:])
            byol = consistency(fa, fb, za, zb, training=False)
            total = compact + t["ha_weight"] * adapt
            total += t["mmd_weight"] * mmd + t["byol_weight"] * byol
        update(tape, total, rule_parameters, rule_opt)
        r_s.assign(tf.maximum(r_s, 0.0))
        r_t.assign(tf.maximum(r_t, 0.0))
        return tf.stack([total, compact, adapt, mmd, byol, r_s, r_t])

    rng = np.random.default_rng(seed)
    epochs = t["epochs"]
    with (output / "training_loss.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "lr", "total", "svdd", "ha", "mmd", "byol", "radius_source", "radius_target"])
        for epoch in range(epochs):
            decay = epoch / max(1, epochs - 1)
            rate = t["initial_lr"] * math.pow(t["final_lr"] / t["initial_lr"], decay)
            head_opt.learning_rate.assign(rate)
            rule_opt.learning_rate.assign(rate)
            target_groups = np.split(rng.permutation(len(target)), len(target) // size)
            groups = np.split(rng.permutation(len(source)), len(source) // size)
            values = [step(source[group], target[target_groups[i % len(target_groups)]]).numpy()
                      for i, group in enumerate(groups)]
            summary = np.mean(values, axis=0)
            writer.writerow([epoch + 1, rate, *map(float, summary)])
            stream.flush()
            print(f"Offline epoch {epoch + 1}/{epochs} loss={summary[0]:.6f}", flush=True)

    encoder.save_weights(str(output / "encoder.weights.h5"))
    np.savez(output / "offline_state.npz", mean=mean, std=std,
             center_source=summarize(source)[0], center_target=summarize(target)[0],
             radius_source=r_s.numpy(), radius_target=r_t.numpy())
    write_json(output / "manifest.json", {
        "config": config, "seed": seed, "tensorflow": tf.__version__,
        "inputs": input_hashes(root, config["source"] + config["target"]),
        "artifacts": {name: sha256(output / name) for name in
                      ("encoder.weights.h5", "offline_state.npz")},
    })


def data_augment(x):
    """Independently draw Gaussian jitter and per-record amplitude scaling."""
    x = tf.cond(tf.random.uniform(()) < 0.5,
                lambda: x + tf.random.normal(tf.shape(x), stddev=0.05),
                lambda: x)
    return tf.cond(tf.random.uniform(()) < 0.5,
                   lambda: x * tf.random.uniform((tf.shape(x)[0], 1, 1), 0.9, 1.1),
                   lambda: x)
