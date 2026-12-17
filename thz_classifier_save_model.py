# Copyright (c) 2026 Jiaxing Guo

"""Train the THz vortex ANN on simulated field maps and save a reusable run."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from evaluate import report
from thz_data import class_order, encode, load_images, load_labels

# The encoding network follows the supplied notebook. Ranging follows Fig. 5b.
PROFILES = {"encoding": ((6000, 2500, 250), 25), "ranging": ((500,), 80)}


def build_model(inputs, hidden, outputs, learning_rate):
    from tensorflow import keras

    model = keras.Sequential(name="thz_vortex_ann")
    model.add(keras.Input(shape=(inputs,)))
    for units in hidden:
        model.add(keras.layers.Dense(units, activation="relu"))
    model.add(keras.layers.Dense(outputs, activation="softmax"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def train(images, labels, out, profile="encoding", column="SPECIES",
          num_classes=None, epochs=50, batch_size=50, learning_rate=0.005,
          test_size=0.33, seed=42):
    """Fit on simulation data only. A zero test fraction uses all supplied rows."""
    hidden, expected = PROFILES[profile]
    if num_classes is not None:
        expected = num_classes
    if expected < 2 or not 0 <= test_size < 1:
        raise ValueError("Need >= 2 classes and 0 <= test_size < 1")
    if epochs < 1 or batch_size < 1 or not 0 < learning_rate < np.inf:
        raise ValueError("Epochs, batch size and learning rate must be positive")
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Choose a new run directory: {out}")
    names, x = load_images(images)
    raw = load_labels(labels, names, column)
    classes = class_order(raw)
    if len(classes) != expected:
        raise ValueError(f"Expected {expected} classes but found {len(classes)}. "
                         "Check the profile, labels or --num-classes.")
    y = encode(raw, classes)
    fit = np.arange(len(names))
    test = np.array([], dtype=int)
    if test_size:
        fit, test = train_test_split(fit, test_size=test_size, random_state=seed)
    if len(np.unique(y[fit])) != expected:
        raise ValueError("Some classes have no training examples. Reduce --test-size "
                         "or supply more data.")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    model = build_model(x.shape[1], hidden, expected, learning_rate)
    config = dict(profile=profile, classes=classes, column=column, hidden=hidden,
                  channels=len(images), input_features=x.shape[1], image_size=[28, 28],
                  epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
                  test_size=test_size, seed=seed, tensorflow=tf.__version__)
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False),
                                     encoding="utf-8")
    split = pd.DataFrame({"filename": names, "label": raw, "split": "train"})
    split.loc[test, "split"] = "holdout"
    split.to_csv(out / "split.csv", index=False)
    print(f"{profile}: {len(fit)} train, {len(test)} holdout, {expected} classes")
    targets = tf.keras.utils.to_categorical(y[fit], num_classes=expected)
    history = model.fit(x[fit], targets, epochs=epochs, batch_size=batch_size, verbose=2)
    model.save(out / "model.keras")
    pd.DataFrame(history.history).to_csv(out / "history.csv", index_label="epoch_index")
    if len(test):
        report(model, x[test], np.asarray(names)[test], classes, out / "holdout", y[test])
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", required=True, help="Ordered image folders")
    parser.add_argument("--labels", required=True, help="Local label CSV")
    parser.add_argument("--out", required=True, help="New training directory")
    parser.add_argument("--profile", choices=PROFILES, default="encoding")
    parser.add_argument("--column", default="SPECIES")
    parser.add_argument("--num-classes", type=int, help="Override the profile class count")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--test-size", type=float, default=0.33,
                        help="Simulation holdout fraction, or 0 for no holdout")
    parser.add_argument("--seed", type=int, default=42)
    train(**vars(parser.parse_args()))
