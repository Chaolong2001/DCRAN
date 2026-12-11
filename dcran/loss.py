"""Losses for the manuscript-aligned protocol."""
import tensorflow as tf


def squared_distance(features, center):
    return tf.reduce_sum(tf.square(features - center), axis=1)


def svdd(features, center, radius, nu):
    gap = squared_distance(features, center) - tf.square(radius)
    return tf.square(radius) + tf.reduce_mean(tf.nn.relu(gap)) / nu


def alignment(center_s, center_t, radius_s, radius_t):
    return tf.reduce_sum(tf.square(center_s - center_t)) + tf.square(radius_s - radius_t)


def linear_mmd(source, target):
    gap = tf.reduce_mean(source, axis=0) - tf.reduce_mean(target, axis=0)
    return tf.reduce_sum(tf.square(gap))


def byol(prediction, target):
    prediction = tf.math.l2_normalize(prediction, axis=1)
    target = tf.math.l2_normalize(tf.stop_gradient(target), axis=1)
    return tf.reduce_mean(tf.reduce_sum(tf.square(prediction - target), axis=1))


def kl(mean, log_variance):
    elements = tf.exp(log_variance) + tf.square(mean) - 1 - log_variance
    return 0.5 * tf.reduce_mean(tf.reduce_sum(elements, axis=1))
