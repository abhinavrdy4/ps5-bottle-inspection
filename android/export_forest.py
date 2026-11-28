"""Export the fitted sklearn tree topology and leaf distributions for Android."""
from pathlib import Path

import joblib
import numpy as np

root = Path(__file__).resolve().parent
model = joblib.load(root.parent / "surface.joblib")
arrays = {}
assert model.classes_.tolist() == [0, 1, 2]
for i, estimator in enumerate(model.estimators_):
    tree = estimator.tree_
    weights = tree.value[:, 0, :]
    arrays[f"prob_{i}"] = weights / weights.sum(axis=1, keepdims=True)
    arrays[f"feature_{i}"] = tree.feature.astype(np.int32)
    arrays[f"left_{i}"] = tree.children_left.astype(np.int32)
    arrays[f"right_{i}"] = tree.children_right.astype(np.int32)
    arrays[f"threshold_{i}"] = tree.threshold
output = root / "app/src/main/assets/surface-trees.npz"
np.savez_compressed(output, count=len(model.estimators_), **arrays)
