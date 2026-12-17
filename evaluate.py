# Copyright (c) 2026 Jiaxing Guo

"""Evaluate an independent dataset or predict labels for new THz field maps."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss

from thz_data import encode, load_images, load_labels


def plot_matrix(counts, classes, output):
    from matplotlib.figure import Figure

    size = max(6, len(classes) * 0.34 + 2)
    fig = Figure(figsize=(size, size), layout="constrained")
    ax = fig.subplots()
    totals = counts.sum(axis=1, keepdims=True)
    fractions = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float),
                          where=totals != 0)
    # An unobserved class has no defined recall. Leave that row gray.
    fractions[totals.ravel() == 0] = np.nan
    ax.set_facecolor("#e6e6e6")
    heatmap = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    ticks = np.arange(len(classes))
    labels = classes if max(map(len, classes)) <= 8 else ticks
    ax.set_xticks(ticks, labels, rotation=90)
    ax.set_yticks(ticks, labels)
    ax.set(xlabel="Predicted class", ylabel="True class",
           title="THz field classification" if labels is classes else
                 "THz field classification (class indices)")
    if len(classes) <= 30:
        for i, j in zip(*counts.nonzero()):
            ax.text(j, i, f"{fractions[i, j]:.0%}", ha="center", va="center",
                    fontsize=7, color="white" if fractions[i, j] > 0.55 else "#112942")
    fig.colorbar(heatmap, ax=ax, shrink=0.76, label="Fraction within true class")
    fig.savefig(output, dpi=200)


def report(model, x, names, classes, out, truth=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    probabilities = model.predict(x, verbose=0)
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite predictions. Check inputs and training history.")
    predicted = probabilities.argmax(axis=1)
    rows = pd.DataFrame({"filename": names, "predicted": np.asarray(classes)[predicted],
                         "confidence": probabilities.max(axis=1)})
    if truth is not None:
        rows.insert(1, "true", np.asarray(classes)[truth])
    rows.to_csv(out / "predictions.csv", index=False)
    if truth is None:
        return
    indices = np.arange(len(classes))
    counts = confusion_matrix(truth, predicted, labels=indices)
    frame = pd.DataFrame(counts, index=classes, columns=classes)
    frame.to_csv(out / "confusion_counts.csv", index_label="true/predicted")
    metrics = {"samples": len(names), "accuracy": float(accuracy_score(truth, predicted)),
               "cross_entropy": float(log_loss(truth, probabilities, labels=indices))}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"{out}: {len(names)} images, accuracy {metrics['accuracy']:.2%}")
    plot_matrix(counts, classes, out / "confusion_matrix.png")


def evaluate(run, images, out, labels=None, column=None):
    from tensorflow import keras

    run = Path(run)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if len(images) != config["channels"]:
        raise ValueError("Provide the same number and order of channels as in training")
    classes = config["classes"]
    names, x = load_images(images)
    truth = None
    if labels is not None:
        truth = encode(load_labels(labels, names, column or config["column"]), classes)
    model = keras.models.load_model(run / "model.keras", compile=False)
    if model.input_shape[-1] != x.shape[1] or model.output_shape[-1] != len(classes):
        raise ValueError("Incompatible model, class list or input dimensions")
    report(model, x, names, classes, out, truth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Training directory")
    parser.add_argument("--images", nargs="+", required=True, help="Ordered input folders")
    parser.add_argument("--labels", help="Omit for prediction only")
    parser.add_argument("--column", help="Override the training label column name")
    parser.add_argument("--out", required=True, help="New results directory")
    evaluate(**vars(parser.parse_args()))
