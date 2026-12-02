"""Integrity records for full-split STATE predictions and Cell Eval outputs."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ocoot.evaluate import METRICS
from ocoot.runtime import file_sha256
from .evaluation import prediction_stats, read_scores


SAMPLE_FILES = ("indices.npy", "basal_indices.npy", "prediction_raw.npy")
SCORE_FILES = ("results.csv", "summary.json", "population_counts.json", "real_indices.npy",
               "agg_results.csv", "pred_de.csv", "real_de.csv")


def write_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


@contextmanager
def stage_directory(parent, name):
    # Cell Eval reads existing DE caches; each new scoring attempt starts empty.
    with TemporaryDirectory(dir=parent, prefix=f".{name}-") as temporary:
        staging = Path(temporary) / name
        staging.mkdir()
        yield staging
        staging.rename(parent / name)


def file_hashes(directory, names):
    return {name: file_sha256(directory / name) for name in names}


def checked_samples(directory, data, split, plan, max_value):
    manifest = json.loads((directory / "samples.json").read_text())
    hashes = file_hashes(directory, SAMPLE_FILES)
    if manifest["plan"] != plan or manifest["sha256"] != hashes:
        raise ValueError(f"Frozen {split} samples or plan changed in {directory}")
    indices = np.load(directory / "indices.npy", allow_pickle=False)
    basal = np.load(directory / "basal_indices.npy", allow_pickle=False)
    raw = np.load(directory / "prediction_raw.npy", mmap_mode="r", allow_pickle=False)
    if (indices.dtype != np.int64 or not np.array_equal(indices, data.evaluation_indices(split))
            or basal.dtype != np.int64 or basal.shape != indices.shape
            or np.any(basal < 0) or np.any(basal >= len(data.meta["split"]))
            or not np.all(data.meta["split"][basal] == 3)
            or not np.array_equal(data.meta["cell"][basal], data.meta["cell"][indices])):
        raise ValueError(f"Incorrect frozen {split} indices or source controls in {directory}")
    if (raw.dtype != np.float32 or raw.shape != (len(indices), len(data.vocab["genes"]))
            or not np.isfinite(raw).all() or prediction_stats(raw, max_value) != manifest["raw_stats"]):
        raise ValueError(f"Incorrect frozen {split} expression or raw statistics in {directory}")
    return indices, raw, manifest


def floor_evidence(directory, data, indices, identity, *, publish=False):
    """Verify the actual files, target population and all nine macros before sealing or reuse."""
    hashes = file_hashes(directory, SCORE_FILES)
    manifest_path = directory / "manifest.json"
    expected = {**identity, "sha256": hashes}
    if not publish and json.loads(manifest_path.read_text()) != expected:
        raise ValueError(f"Score manifest differs from frozen samples, floor or outputs in {directory}")

    labels = np.asarray(data.vocab["all_genes"])[np.unique(data.meta["pert"][indices])]
    frame = read_scores(directory, labels)
    summary = json.loads((directory / "summary.json").read_text())
    if set(summary) != set(METRICS.values()) or np.isinf(frame.to_numpy(dtype=float)).any():
        raise ValueError(f"Invalid Cell Eval metrics in {directory}")
    means = frame.mean(axis=0, skipna=True).to_numpy(dtype=float)
    saved = np.asarray([summary[name] for name in METRICS.values()], dtype=float)
    # Same tolerance and NaN-aware macro convention as the round-six verifier.
    if not np.isfinite(saved).all() or not np.allclose(means, saved, rtol=0, atol=1e-10):
        raise ValueError(f"Cell Eval summary disagrees with per-perturbation means in {directory}")

    expected_counts = {"generated_cells": len(indices), "real_perturbed_cells": len(indices),
                       "shared_real_controls": int(np.sum(data.meta["cell"][data.control]
                                                         == data.meta["cell"][indices[0]]))}
    real_indices = np.load(directory / "real_indices.npy", allow_pickle=False)
    if (json.loads((directory / "population_counts.json").read_text()) != expected_counts
            or real_indices.dtype != indices.dtype or not np.array_equal(real_indices, indices)):
        raise ValueError(f"Unexpected Cell Eval population in {directory}")
    if publish:
        write_json(manifest_path, expected)
    return summary, {**hashes, "manifest.json": file_sha256(manifest_path)}
