# Copyright (c) 2026 Jiaxing Guo

"""Load local THz field maps and align their class labels."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def _index(folder):
    """Match 1.jpg, 2.jpg, 10.jpg in the notebook's numerical order."""
    folder = Path(folder)
    files = {}
    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if not path.stem.isdecimal():
            raise ValueError(f"Expected a numeric filename, got {path.name}")
        key = int(path.stem)
        if key in files:
            raise ValueError(f"Duplicate image number {key} in {folder}")
        files[key] = path
    if not files:
        raise ValueError(f"No JPG, JPEG or PNG images in {folder}")
    return files


def _pixels(path):
    with Image.open(path) as image:
        gray = image.convert("L").resize((28, 28), Image.Resampling.BICUBIC)
        return np.asarray(gray, dtype=np.float32).ravel() / 255.0


def load_images(folders):
    """One row per observation. Concatenate aligned maps in argument order."""
    channels = [_index(folder) for folder in folders]
    if not channels:
        raise ValueError("Provide at least one image folder")
    ids = sorted(channels[0])
    if any(sorted(channel) != ids for channel in channels[1:]):
        raise ValueError("Image numbers must match across all input folders")
    names = [channels[0][i].name for i in ids]
    x = np.stack([np.concatenate([_pixels(c[i]) for c in channels]) for i in ids])
    return names, x


def load_labels(csv_path, names, column="SPECIES"):
    """Read labels as strings to retain leading zeros in binary codes."""
    table = pd.read_csv(csv_path, dtype=str, keep_default_na=False,
                        encoding="utf-8-sig", skip_blank_lines=False)
    if column not in table or column == "filename":
        raise ValueError(f"Expected a label column named {column!r}")
    if len(table) != len(names):
        raise ValueError(f"Found {len(table)} labels for {len(names)} images")
    if "filename" in table:
        if not table.filename.is_unique or set(table.filename) != set(names):
            raise ValueError("CSV filename must match each first-folder image exactly once")
        table = table.set_index("filename").loc[names]
    else:
        print("Pairing CSV rows with images in numeric order. Check row alignment.")
    labels = table[column].str.strip()
    if labels.isna().any() or labels.eq("").any():
        raise ValueError("Labels cannot be blank")
    return labels.to_numpy()


def class_order(labels):
    classes = sorted(set(labels))
    if all(label.isdecimal() for label in classes):
        classes.sort(key=int)
    return classes


def encode(labels, classes):
    unknown = set(labels) - set(classes)
    if unknown:
        raise ValueError(f"Labels absent from the trained class list: {sorted(unknown)}")
    index = {name: i for i, name in enumerate(classes)}
    return np.array([index[label] for label in labels], dtype=np.int32)
