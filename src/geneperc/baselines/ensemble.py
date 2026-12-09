"""Align baseline prediction IDs and average predictions before computing correlations."""
from pathlib import Path

import numpy as np


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        result = {key: z[key] for key in z.files}
    for key in ("gene_ids", "sample_ids"):
        values = result[key].astype(str)
        if values.ndim != 1 or len(set(values)) != len(values):
            raise ValueError(f"{path}: duplicate or non-vector {key}")
        result[key] = values
    prediction = result["prediction"]
    if prediction.shape != (len(result["gene_ids"]), len(result["sample_ids"])):
        raise ValueError(f"{path}: prediction must be gene x individual")
    if not np.isfinite(prediction).all():
        raise ValueError(f"{path}: non-finite predictions")
    return result


def average_predictions(paths, output):
    members = [_load(path) for path in paths]
    if not members:
        raise ValueError("Supply at least one prediction file")
    first = members[0]
    aligned, targets = [], []
    for member in members:
        indices = []
        for key in ("gene_ids", "sample_ids"):
            if set(first[key]) != set(member[key]):
                raise ValueError(f"Members contain different {key}")
            lookup = {identifier: index for index, identifier in enumerate(member[key])}
            indices.append([lookup[identifier] for identifier in first[key]])
        index = np.ix_(*indices)
        aligned.append(np.asarray(member["prediction"][index], dtype=np.float64))
        if "target" in member:
            if member["target"].shape != member["prediction"].shape:
                raise ValueError("Target shape differs from prediction")
            targets.append(member["target"][index])
    result = {"gene_ids": first["gene_ids"], "sample_ids": first["sample_ids"],
              "prediction": np.mean(np.stack(aligned), axis=0),
              "member_files": np.asarray([Path(path).name for path in paths])}
    if targets:
        if len(targets) != len(members) or not all(np.array_equal(targets[0], t) for t in targets[1:]):
            raise ValueError("Targets differ between members")
        result["target"] = targets[0]
        p = result["prediction"] - result["prediction"].mean(axis=1, keepdims=True)
        y = targets[0] - targets[0].mean(axis=1, keepdims=True)
        denominator = np.sqrt(np.sum(p * p, axis=1) * np.sum(y * y, axis=1))
        result["gene_Pearson"] = np.divide(np.sum(p * y, axis=1), denominator,
                                            out=np.full(len(p), np.nan), where=denominator > 0)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result)
    return result
