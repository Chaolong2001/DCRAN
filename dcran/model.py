"""Trainable multiband encoder, BYOL heads, and online variational head."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, Sequential, layers


def fir_kernels():
    """Hamming-windowed kernels at cutoffs expressed in cycles per sample."""
    def lowpass(taps, cutoff):
        n = np.arange(taps) - taps // 2
        return 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)

    impulse = np.zeros(17)
    impulse[8] = 1
    return (
        lowpass(65, 0.1),
        lowpass(33, 0.3) - lowpass(33, 0.1),
        impulse - lowpass(17, 0.3),
    )


def stability(response):
    amplitude = tf.reduce_mean(tf.abs(response), axis=1) + 1e-6
    rms = tf.sqrt(tf.reduce_mean(tf.square(response), axis=1)) + 1e-6
    return tf.reduce_mean(tf.math.log(amplitude / rms), axis=1)


class Encoder(Model):
    def __init__(self, options):
        super().__init__(name="encoder")
        self.gamma = options["gamma"]
        self.front = []
        self.branches = []
        for band, kernel, stride, pool in zip(
            ("low", "mid", "high"), fir_kernels(), (8, 4, 2), (4, 2, 2)
        ):
            weights = np.repeat(kernel[:, None, None], 32, axis=2).astype(np.float32)
            self.front.append(layers.Conv1D(
                32, len(kernel), strides=stride, padding="same",
                kernel_initializer=tf.keras.initializers.Constant(weights), name=f"{band}_conv",
            ))
            self.branches.append(Sequential([
                layers.ReLU(),
                layers.BatchNormalization(),
                layers.MaxPooling1D(pool, strides=pool),
                layers.Conv1D(32, 3, padding="same", activation="relu"),
                layers.GlobalAveragePooling1D(),
            ], name=f"{band}_features"))
        self.attention = Sequential([
            layers.Dense(12, activation="relu"),
            layers.Dense(3),
        ], name="attention")
        self.fusion = Sequential([
            layers.Dense(256, activation="relu"),
            layers.Dense(128),
        ], name="fusion")

    def call(self, x, training=False):
        responses = [layer(x) for layer in self.front]
        bands = tf.stack([branch(r, training=training)
                          for branch, r in zip(self.branches, responses)], axis=1)
        hints = tf.stack([stability(tf.stop_gradient(r)) for r in responses], axis=1)
        logits = self.attention(tf.reduce_mean(bands, axis=2), training=training)
        weights = tf.nn.softmax(logits + self.gamma * hints, axis=1)
        fused = tf.reduce_sum(bands * weights[..., None], axis=1)
        return self.fusion(fused, training=training), weights


def projection(name):
    return Sequential([
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dense(128),
    ], name=name)


class VariationalHead(Model):
    def __init__(self):
        super().__init__(name="variational_head")
        self.shared = layers.Dense(128, activation="relu")
        self.mean = layers.Dense(128, name="mean")
        self.log_variance = layers.Dense(128, name="log_variance")

    def call(self, features):
        hidden = self.shared(features)
        return self.mean(hidden), self.log_variance(hidden)
