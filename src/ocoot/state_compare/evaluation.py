"""Predict from unpaired controls, then score in the round-six evaluator."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ocoot.evaluate import METRICS, official_metrics
from ocoot.postprocess import apply_zero_floor
from .data import condition_groups


@torch.inference_mode()
def predict(model, sets, features, indices, seed, *, pad_short_sets=True):
    """Place predictions and source controls in the caller's exact row order."""
    data = sets.data
    if indices.ndim != 1 or np.any(indices < 0):
        raise ValueError("Expected a vector of nonnegative held-out row indices")
    splits = np.unique(data.meta["split"][indices])
    if len(splits) != 1 or splits[0] not in (1, 2) or len(np.unique(indices)) != len(indices):
        raise ValueError("Prediction requests must contain distinct rows of one held-out split")
    model.eval()
    set_size = model.cell_sentence_len
    cell, pert = data.meta["cell"][indices], data.meta["pert"][indices]
    groups = condition_groups(cell, pert, np.arange(len(indices)))
    predictions = np.empty((len(indices), len(data.vocab["genes"])), dtype=np.float32)
    basal_rows = np.empty(len(indices), dtype=np.int64)
    for (line, target), positions in groups.items():
        rng = np.random.default_rng([seed, int(splits[0]), line, target])
        pool = sets.controls[line]
        rem = len(positions) % set_size
        pad = (set_size - rem) if (pad_short_sets and rem) else 0
        total_needed = len(positions) + pad
        # Sample without replacement whenever the control pool is large enough,
        # matching training and preventing duplicate deterministic predictions.
        drawn = rng.choice(pool, size=total_needed, replace=total_needed > len(pool))
        basal_rows[positions] = drawn[:len(positions)]
        extra_basal = drawn[len(positions):]
        for start in range(0, len(positions), set_size):
            chunk = positions[start:start + set_size]
            chunk_basal = basal_rows[chunk]
            chunk_pert = pert[chunk]
            if pad_short_sets and len(chunk) < set_size:
                chunk_basal = np.concatenate((chunk_basal, extra_basal))
                chunk_pert = np.concatenate((chunk_pert, np.full(len(extra_basal), target, dtype=pert.dtype)))
            batch = sets.inputs(chunk_basal, chunk_pert, features)
            prediction = model(batch, padded=False).float().cpu().numpy()
            if prediction.shape != (len(chunk_basal), predictions.shape[1]):
                raise ValueError("STATE output shape does not match the requested cells and genes")
            predictions[chunk] = prediction[:len(chunk)]
    if not np.isfinite(predictions).all():
        raise FloatingPointError("Non-finite STATE predictions")
    return predictions, basal_rows


@torch.inference_mode()
def validation_energy(model, data, indices, predictions, device):
    """Macro-average per-condition energy distance on held-out validation cells."""
    if not np.all(data.meta["split"][indices] == 1):
        raise ValueError("validation_energy may only read validation rows (split == 1)")
    groups = condition_groups(data.meta["cell"][indices], data.meta["pert"][indices], np.arange(len(indices)))
    losses = []
    for positions in groups.values():
        pred_t = torch.from_numpy(np.asarray(predictions[positions], dtype=np.float32)).to(device).unsqueeze(0)
        real_t = torch.from_numpy(np.asarray(data.x[indices[positions]], dtype=np.float32)).to(device).unsqueeze(0)
        value = float(model.loss_fn(pred_t, real_t).mean().item())
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite validation energy distance")
        losses.append(value)
    return float(np.mean(losses))


def prediction_stats(raw, max_value=14.0):
    """Summarize raw prediction range and how many entries exceed eval_max_value."""
    arr = raw if isinstance(raw, np.ndarray) else np.asarray(raw)
    clipped = int((arr > max_value).sum()) if max_value is not None else 0
    return {
        "raw_min": float(arr.min()),
        "raw_max": float(arr.max()),
        "negative_fraction": float((arr < 0).mean()),
        "zero_fraction": float((arr == 0).mean()),
        "eval_max_value": float(max_value) if max_value is not None else None,
        "above_eval_max_count": clipped,
        "above_eval_max_fraction": float(clipped / arr.size),
    }


def prepare_for_scoring(raw, floor, max_value=14.0):
    """Apply registered zero floor and optional upper-bound clip matching upstream STATE."""
    if max_value is not None and (
            isinstance(max_value, bool) or not isinstance(max_value, (int, float))
            or not math.isfinite(max_value) or not 0.0 < max_value < 15.0):
        raise ValueError("eval_max_value must be None or a finite number in (0, 15)")
    floored = apply_zero_floor(raw, floor)
    if max_value is not None:
        bound = np.asarray(max_value, dtype=floored.dtype)
        floored = np.minimum(floored, bound)
    return floored


def save_predictions(model, sets, features, split, seed, directory, *, pad_short_sets=True, max_value=14.0):
    """Keep the common raw samples and both row mappings for all postprocessing."""
    data = sets.data
    indices = data.evaluation_indices(split)
    raw, controls = predict(model, sets, features, indices, seed, pad_short_sets=pad_short_sets)
    np.save(directory / "indices.npy", indices)
    np.save(directory / "basal_indices.npy", controls)
    np.save(directory / "prediction_raw.npy", raw)
    return indices, raw, prediction_stats(raw, max_value=max_value)


def score_floor(data, indices, raw, floor, directory, *, max_value=14.0):
    scored = prepare_for_scoring(raw, floor, max_value=max_value)
    return official_metrics(data, indices, scored, directory, de=True)


def read_scores(path, labels):
    scores = pd.read_csv(Path(path) / "results.csv", float_precision="round_trip")
    scores = scores.set_index("perturbation", verify_integrity=True)
    if set(scores.index) != set(labels) or not set(METRICS).issubset(scores.columns):
        raise ValueError(f"Incomplete perturbation library or metric columns in {path}")
    return scores.loc[labels, list(METRICS)]


def paired_comparison(data, state_metrics, archived_metrics, *, left_name="state", right_name="ocoot_repro6"):
    """Aggregate full-library scores and paired perturbation bootstrap intervals."""
    target_names = np.asarray(data.vocab["all_genes"])
    test_labels = target_names[np.unique(data.meta["pert"][data.test])]
    train_labels = target_names[np.unique(data.meta["pert"][data.train])]

    left_table = read_scores(state_metrics, test_labels)
    right_table = read_scores(archived_metrics, test_labels)
    right_short = "ocoot" if right_name == "ocoot_repro6" else right_name
    seen = np.isin(test_labels, train_labels)
    subsets = {"all": test_labels, "seen_in_other_lines": test_labels[seen],
               "globally_unseen": test_labels[~seen]}
    rows = []
    for subset, labels in subsets.items():
        for key, name in METRICS.items():
            left = left_table.loc[labels, key].to_numpy(dtype=float)
            right = right_table.loc[labels, key].to_numpy(dtype=float)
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
                left_name: left.mean() if len(left) else np.nan,
                right_name: right.mean() if len(right) else np.nan,
                f"n_{left_name}": len(left), f"n_{right_short}": len(right), "n_paired": len(differences),
                f"{left_name}_minus_{right_short}_paired": delta, "ci_low": low, "ci_high": high,
            })
    return pd.DataFrame(rows)
