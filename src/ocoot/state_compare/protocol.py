"""Bind the run to its inputs and freeze validation choices before testing."""
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from ocoot.postprocess import quality_checks, selection_score
from ocoot.runtime import file_sha256
from .data import round6_identity
from .evaluation import paired_comparison, save_predictions, score_floor
from .training import checked_best, write_json


def describe_run(config, data, features, n_missing, plan, root):
    import cell_eval

    identity = round6_identity(data, features if config.perturbation_features == "esm2" else None)
    reference = root / "paper/cell_eval_reference/src/cell_eval"
    installed = Path(cell_eval.__file__).parent
    evaluator = hashlib.sha256()
    for path in sorted(reference.rglob("*.py")):
        relative = path.relative_to(reference)
        source = path.read_bytes()
        if source != (installed / relative).read_bytes():
            raise ValueError("Install the round-six Cell Eval from ./paper/cell_eval_reference")
        evaluator.update(str(relative).encode() + b"\0" + source)
    versions = {key: version(key) for key in ("arc-state", "transformers", "geomloss", "lightning",
                                               "torch", "numpy", "cell-eval", "pdex", "polars", "scipy")}
    if versions["cell-eval"] != "0.8.2" or versions["pdex"] != "0.3.0":
        raise ValueError("Scoring requires Cell Eval 0.8.2 and pdex 0.3.0")
    package = Path(__file__).resolve().parent.parent
    code = [*Path(__file__).resolve().parent.glob("*.py"),
            *(package / name for name in ("evaluate.py", "postprocess.py", "data.py",
                                          "distributed.py", "runtime.py"))]
    source_hashes = {str(p.relative_to(package)): file_sha256(p) for p in sorted(code)}
    source_hashes["scripts/cmp_state.py"] = file_sha256(root / "scripts/cmp_state.py")
    source_hashes["cell_eval"] = evaluator.hexdigest()
    train_perts = np.unique(data.meta["pert"][data.train])
    split_counts = {}
    for name, rows in (("train", data.train), ("validation", data.val), ("test", data.test)):
        perts = np.unique(data.meta["pert"][rows])
        split_counts[name] = {"cells": len(rows), "targets": len(perts),
                              "absent_from_training": len(np.setdiff1d(perts, train_perts))}
    controls = data.meta["cell"][data.control]
    return {
        "config": asdict(config), "versions": versions, "data": identity,
        "feature_sha256": hashlib.sha256(features.numpy().tobytes()).hexdigest(),
        "feature_dim": features.shape[1], "missing_target_indicators": n_missing,
        "split_counts": split_counts,
        "control_cells": {line: int((controls == i).sum()) for i, line in enumerate(data.vocab["cell_lines"])},
        "validation_plan": plan, "code_sha256": source_hashes,
    }


def bind_json(path, expected):
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Run settings differ from {path}. Use a separate run directory.")
    else:
        write_json(path, expected)


@contextmanager
def stage_directory(run, name):
    # Cell Eval can reuse DE files. Publish only complete, freshly scored directories.
    with TemporaryDirectory(dir=run, prefix=f".{name}-") as temporary:
        directory = Path(temporary) / name
        directory.mkdir()
        yield directory
        directory.rename(run / name)


def floor_selection(scores, plan):
    candidates = []
    for floor in plan["floors"]:
        metrics = scores[floor]
        candidates.append({
            "zero_floor": floor, "metrics": metrics,
            "checks": quality_checks(metrics, plan["quality_thresholds"]),
            "score": selection_score(metrics, plan["calibration"]["mse_weight"]),
        })
    # Retain weaker baselines even if neither floor meets the OCOO-T reproduction thresholds.
    chosen = max(candidates, key=lambda c: (all(c["checks"].values()), c["score"], -c["zero_floor"]))
    return {"zero_floor": chosen["zero_floor"], "candidates": candidates}


def evaluate_stage(action, model, sets, features, run, protocol, plan, archive):
    complete_training = run / "training_complete.json"
    if not complete_training.exists():
        raise ValueError("Complete STATE training before running freeze or test")
    training = json.loads(complete_training.read_text())
    if training["protocol"] != protocol:
        raise ValueError("Training and scoring protocols differ")
    best = training["best"]
    checkpoint = checked_best(run, best)
    identity = {"protocol": protocol, "checkpoint_sha256": best["sha256"], "step": best["step"]}
    seed = plan["calibration"]["seed"]
    selection_path = run / "validation/selection.json"
    if action == "freeze" and not selection_path.exists():
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        with stage_directory(run, "validation") as directory:
            indices, raw = save_predictions(model, sets, features, "validation", seed, directory)
            scores = {floor: score_floor(sets.data, indices, raw, floor, directory / f"floor_{floor:g}")
                      for floor in plan["floors"]}
            write_json(directory / "selection.json", {**identity, **floor_selection(scores, plan)})

    if not selection_path.exists():
        raise ValueError("Run freeze to score the complete validation split before testing")
    selection = json.loads(selection_path.read_text())
    saved_scores = {floor: json.loads((selection_path.parent / f"floor_{floor:g}/summary.json").read_text())
                    for floor in plan["floors"]}
    if selection != {**identity, **floor_selection(saved_scores, plan)}:
        raise ValueError("Frozen checkpoint, validation scores or floor selection has changed")
    if action == "freeze":
        return selection
    if action != "test":
        raise ValueError(f"Unknown evaluation stage {action!r}")

    references = {"selected": archive / "test_full_postprocess/metrics",
                  "clamp0": archive / "test_full_clamp0/metrics"}
    test_plan = {**identity, "zero_floor": selection["zero_floor"], "seed": seed,
                 "selection_sha256": file_sha256(selection_path),
                 "reference_sha256": {k: file_sha256(v / "results.csv") for k, v in references.items()}}
    bind_json(run / "test_plan.json", test_plan)
    return score_frozen_test(model, sets, features, run, checkpoint, test_plan, references)


def score_frozen_test(model, sets, features, run, checkpoint, test_plan, references):
    complete = run / "test/complete.json"
    directory = complete.parent
    if complete.exists():
        record = json.loads(complete.read_text())
        if record["plan"] != test_plan or any(file_sha256(complete.parent / name) != expected
                                              for name, expected in record["sha256"].items()):
            raise ValueError("Completed test artifacts differ from the frozen test")
        return record

    # Commit the generated population before the first DE call. A failed scorer
    # can be retried without drawing a second test population.
    if not directory.exists():
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        with stage_directory(run, "test") as staging:
            save_predictions(model, sets, features, "test", test_plan["seed"], staging)
            names = ("indices.npy", "basal_indices.npy", "prediction_raw.npy")
            write_json(staging / "samples.json", {
                "plan": test_plan, "sha256": {name: file_sha256(staging / name) for name in names},
            })
    samples = json.loads((directory / "samples.json").read_text())
    if samples["plan"] != test_plan or any(file_sha256(directory / name) != expected
                                            for name, expected in samples["sha256"].items()):
        raise ValueError("Frozen test samples changed before scoring completed")
    indices = np.load(directory / "indices.npy")
    raw = np.load(directory / "prediction_raw.npy", mmap_mode="r")
    floors = {"selected": test_plan["zero_floor"], "clamp0": 0.0}
    scores = {}
    evidence = {**samples["sha256"], "samples.json": file_sha256(directory / "samples.json")}
    for floor in sorted(set(floors.values())):
        folder = f"floor_{floor:g}"
        if not (directory / folder).exists():
            with stage_directory(directory, folder) as staging:
                score_floor(sets.data, indices, raw, floor, staging)
        scores[floor] = json.loads((directory / folder / "summary.json").read_text())
        for name in ("summary.json", "results.csv", "population_counts.json", "real_indices.npy"):
            evidence[f"{folder}/{name}"] = file_sha256(directory / folder / name)
    comparisons = []
    for mode, floor in floors.items():
        rows = paired_comparison(sets.data, directory / f"floor_{floor:g}", references[mode])
        comparisons.append(rows.assign(comparison=mode, state_floor=floor))
    temporary = directory / "comparison.csv.tmp"
    pd.concat(comparisons, ignore_index=True).to_csv(temporary, index=False)
    temporary.replace(directory / "comparison.csv")
    evidence["comparison.csv"] = file_sha256(directory / "comparison.csv")
    record = {"plan": test_plan, "metrics": {mode: scores[floor] for mode, floor in floors.items()},
              "sha256": evidence}
    write_json(complete, record)
    return record
