"""Predict from unpaired controls, then score in the round-six evaluator."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ocoot.evaluate import METRICS, official_metrics
from ocoot.postprocess import apply_zero_floor
from .data import condition_groups


@torch.inference_mode()
def predict(model, sets, features, indices, seed):
    """Place predictions and source controls in the caller's exact row order."""
    data = sets.data
    if indices.ndim != 1 or np.any(indices < 0):
        raise ValueError("Expected a vector of nonnegative held-out row indices")
    splits = np.unique(data.meta["split"][indices])
    if len(splits) != 1 or splits[0] not in (1, 2) or len(np.unique(indices)) != len(indices):
        raise ValueError("Prediction requests must contain distinct rows of one held-out split")
    model.eval()
    cell, pert = data.meta["cell"][indices], data.meta["pert"][indices]
    groups = condition_groups(cell, pert, np.arange(len(indices)))
    predictions = np.empty((len(indices), len(data.vocab["genes"])), dtype=np.float32)
    basal_rows = np.empty(len(indices), dtype=np.int64)
    for (line, target), positions in groups.items():
        rng = np.random.default_rng([seed, int(splits[0]), line, target])
        basal_rows[positions] = rng.choice(sets.controls[line], size=len(positions), replace=True)
        for start in range(0, len(positions), model.cell_sentence_len):
            chunk = positions[start:start + model.cell_sentence_len]
            batch = sets.inputs(basal_rows[chunk], pert[chunk], features)
            # One homogeneous set, including a genuinely shorter final set.
            prediction = model(batch, padded=False).float().cpu().numpy()
            if prediction.shape != (len(chunk), predictions.shape[1]):
                raise ValueError("STATE output shape does not match the requested cells and genes")
            predictions[chunk] = prediction
    if not np.isfinite(predictions).all():
        raise FloatingPointError("Non-finite STATE predictions")
    return predictions, basal_rows


def save_predictions(model, sets, features, split, seed, directory):
    """Keep the common raw samples and both row mappings for all postprocessing."""
    data = sets.data
    indices = data.evaluation_indices(split)
    raw, controls = predict(model, sets, features, indices, seed)
    np.save(directory / "indices.npy", indices)
    np.save(directory / "basal_indices.npy", controls)
    np.save(directory / "prediction_raw.npy", raw)
    return indices, raw


def score_floor(data, indices, raw, floor, directory):
    return official_metrics(data, indices, apply_zero_floor(raw, floor), directory, de=True)


def paired_comparison(data, state_metrics, archived_metrics):
    """Aggregate full-library scores and paired perturbation bootstrap intervals."""
    target_names = np.asarray(data.vocab["all_genes"])
    test_labels = target_names[np.unique(data.meta["pert"][data.test])]
    train_labels = target_names[np.unique(data.meta["pert"][data.train])]

    def read_scores(path):
        scores = pd.read_csv(Path(path) / "results.csv").set_index("perturbation", verify_integrity=True)
        if set(scores.index) != set(test_labels) or not set(METRICS).issubset(scores.columns):
            raise ValueError(f"Incomplete perturbation library or metric columns in {path}")
        return scores.loc[test_labels, list(METRICS)]

    state = read_scores(state_metrics)
    ocoot = read_scores(archived_metrics)
    seen = np.isin(test_labels, train_labels)
    subsets = {"all": test_labels, "seen_in_other_lines": test_labels[seen],
               "globally_unseen": test_labels[~seen]}
    rows = []
    for subset, labels in subsets.items():
        for key, name in METRICS.items():
            left = state.loc[labels, key].to_numpy(dtype=float)
            right = ocoot.loc[labels, key].to_numpy(dtype=float)
            paired = np.isfinite(left) & np.isfinite(right)
            differences = left[paired] - right[paired]
            low = high = delta = np.nan
            if len(differences):
                rng = np.random.default_rng(42)
                bootstrap = rng.choice(differences, (2000, len(differences))).mean(axis=1)
                low, high = np.quantile(bootstrap, [0.025, 0.975])
                delta = differences.mean()
            left = left[np.isfinite(left)]
            right = right[np.isfinite(right)]
            rows.append({
                "subset": subset, "metric": name, "n_targets": len(labels),
                "state": left.mean() if len(left) else np.nan,
                "ocoot_repro6": right.mean() if len(right) else np.nan,
                "n_state": len(left), "n_ocoot": len(right), "n_paired": len(differences),
                "state_minus_ocoot_paired": delta, "ci_low": low, "ci_high": high,
            })
    return pd.DataFrame(rows)
