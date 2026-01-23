"""
dp_model_v2.py

Train a differentially private model on dataset v2 using
TensorFlow Privacy and report epsilon via compute_dp_sgd_privacy.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow_privacy.privacy.optimizers.dp_optimizer_keras import (
    DPKerasSGDOptimizer,
)
from tensorflow_privacy.privacy.analysis.compute_dp_sgd_privacy_lib import (
    compute_dp_sgd_privacy,
)
TRAIN_PATH = "train_v2.csv"
TEST_PATH = "test_v2.csv"
DP_METRICS_PATH = "dp_metrics_v2.json"


def load_data():

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    feature_cols = ["age", "weight", "height"]
    X_train = train_df[feature_cols].to_numpy().astype("float32")
    y_train = train_df["total_lift"].to_numpy().astype("float32")

    X_test = test_df[feature_cols].to_numpy().astype("float32")
    y_test = test_df["total_lift"].to_numpy().astype("float32")

    return X_train, y_train, X_test, y_test


def build_model(input_dim: int) -> tf.keras.Model:
    model = models.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(32, activation="relu"),
            layers.Dense(16, activation="relu"),
            layers.Dense(1),
        ]
    )
    return model


def main() -> None:
    X_train, y_train, X_test, y_test = load_data()

    num_examples = X_train.shape[0]
    batch_size = 64
    epochs = 10
    learning_rate = 0.01
    noise_multiplier = 1.1  # tune as needed
    l2_norm_clip = 1.0
    delta = 1e-5  # typical for this scale

    optimizer = DPKerasSGDOptimizer(
        l2_norm_clip=l2_norm_clip,
        noise_multiplier=noise_multiplier,
        num_microbatches=batch_size,
        learning_rate=learning_rate,
    )

    model = build_model(X_train.shape[1])

    per_example_loss = tf.keras.losses.MeanSquaredError(
        reduction=tf.keras.losses.Reduction.NONE,
    )

    model.compile(
        loss=per_example_loss,
        optimizer=optimizer,
        metrics=["mae"],
    )

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(
            buffer_size=len(X_train),
            reshuffle_each_iteration=True,
        )
        .batch(batch_size, drop_remainder=True)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_test, y_test))
        .batch(batch_size, drop_remainder=True)
    )

    model.fit(
        train_ds,
        epochs=epochs,
        verbose=2,
    )

    # Evaluate
    y_pred = model.predict(val_ds)
    y_test_eval = y_test[: len(y_pred)]
    mse = float(np.mean((y_pred.flatten() - y_test_eval) ** 2))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test_eval, y_pred.flatten()))

    # Compute epsilon
    epsilon, _ = compute_dp_sgd_privacy(
        n=num_examples,
        batch_size=batch_size,
        noise_multiplier=noise_multiplier,
        epochs=epochs,
        delta=delta,
    )

    dp_metrics = {
        "rmse": rmse,
        "r2": r2,
        "epsilon": float(epsilon),
        "delta": delta,
        "noise_multiplier": noise_multiplier,
        "batch_size": batch_size,
        "epochs": epochs,
        "n": num_examples,
    }

    print(json.dumps(dp_metrics, indent=2))

    with open(DP_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(dp_metrics, f, indent=2)


if __name__ == "__main__":
    main()
