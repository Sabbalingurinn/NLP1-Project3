"""Preserve Project 2 membership and order; never use held-out rows for training."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

NAMES = ("Negative", "Positive")
SOURCE = {
    "train.parquet": "541418c6fe070c2a82b31e786581605d2db531c7cb34baa02b86b4576a21d4dc",
    "test.parquet": "6f16f9843933504caf9c17410cbeb0449b55b72bbbccbaf59d5544a4999d367b",
}

def fingerprint(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()

def load_splits(root):
    frames = []
    for name, expected in SOURCE.items():
        path = Path(root) / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"{name} is not the pinned Project 2 file")
        frames.append(pd.read_parquet(path, columns=["text", "label_text"]))
    df = pd.concat(frames, ignore_index=True)
    labels = df.label_text.map({"negative": 0, "positive": 1})
    if labels.isna().any() or df.text.isna().any():
        raise ValueError("Unexpected label or missing review")
    ids = np.arange(len(df))
    train, other = train_test_split(ids, test_size=.30, stratify=labels, random_state=42)
    val, test = train_test_split(other, test_size=.5, stratify=labels.iloc[other], random_state=42)
    rng = np.random.default_rng(42)
    train, val, test = map(rng.permutation, (train, val, test))
    indices = {"train": train, "validation": val, "test": test}
    if tuple(map(len, indices.values())) != (34707, 7437, 7438) or len(set(np.concatenate(list(indices.values())))) != len(df):
        raise ValueError("The Project 2 split sizes or disjointness do not match")
    expected = {
        "train": "3fe569c54add383b4b7249ea3465297678599f30dc8c0d48d43ee7186f09ec82",
        "validation": "4eb93d6010100998cfc33aecf6cf1533ca6ffb845ce463d88d2139a0f0e7514b",
        "test": "ddad92f9b30f95b9c223a1732c4794931a34dff6bb5f1176ea568ed1b1143753",
    }
    if any(fingerprint(rows) != expected[split] for split, rows in indices.items()):
        raise ValueError("The reconstructed membership or order differs from the verified split")
    records = {split: [dict(id=int(i), text=df.text.iat[i], label=int(labels.iat[i])) for i in rows]
               for split, rows in indices.items()}
    return records, {split: {"count": len(rows), "ids_sha256": fingerprint(rows)} for split, rows in indices.items()}

def subset(rows, size, seed):
    if size is None or size == len(rows):
        return rows
    if not 2 <= size < len(rows):
        raise ValueError("Subset must contain at least two rows and no more than its split")
    # Seeded class queues preserve nested subsets across the data-size sweep.
    rng = np.random.default_rng(seed)
    queues = [list(rng.permutation([i for i, row in enumerate(rows) if row["label"] == label]))
              for label in (0, 1)]
    counts = [0, 0]
    out = []
    for j in range(size):
        label = int((j + 1) * len(queues[1]) // len(rows) > counts[1])
        out.append(rows[queues[label][counts[label]]])
        counts[label] += 1
    return out

def external_rows(path):
    frame = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_json(path, lines=True)
    rows = []
    for i, row in enumerate(frame.to_dict("records")):
        label = row["label"]
        if isinstance(label, str):
            label = {"negative": 0, "positive": 1}.get(label.strip().lower())
        if label not in (0, 1) or not isinstance(row["text"], str):
            raise ValueError(f"Invalid record {i}; expected text and binary sentiment label")
        rows.append(dict(id=row.get("id", i), text=row["text"], label=int(label)))
    if not rows or len({str(r["id"]) for r in rows}) != len(rows):
        raise ValueError("Provide non-empty data with unique IDs")
    return rows
