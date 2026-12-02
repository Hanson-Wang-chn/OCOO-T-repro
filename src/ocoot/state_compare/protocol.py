"""Bind the run to its inputs and freeze validation choices before testing."""
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tomllib
from uuid import uuid4
import warnings

import numpy as np
import pandas as pd
import torch
from packaging.requirements import Requirement

from ocoot.postprocess import _quality_margins, quality_checks, selection_score
from ocoot.runtime import file_sha256
from .artifacts import SAMPLE_FILES, checked_samples, file_hashes, floor_evidence, stage_directory, write_json
from .data import round6_identity
from .evaluation import paired_comparison, save_predictions, score_floor
from .training import checked_best


def describe_run(config, data, features, n_missing, initialization, plan, root):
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
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    requirements = [Requirement(text) for text in project["optional-dependencies"]["state"]]
    requirements.extend(Requirement(text) for text in project["dependencies"] if text.startswith("torch=="))
    versions = {key: version(key) for key in ("numpy", "polars", "scipy", "pandas")}
    for requirement in requirements:
        installed_version = version(requirement.name)
        if installed_version not in requirement.specifier:
            raise ValueError(f"Install {requirement} for the registered STATE comparison (found {installed_version})")
        versions[requirement.name] = installed_version
    package = Path(__file__).resolve().parent.parent
    code = [*Path(__file__).resolve().parent.glob("*.py"),
            *(package / name for name in ("evaluate.py", "postprocess.py", "data.py",
                                          "distributed.py", "runtime.py"))]
    source_hashes = {str(p.relative_to(package)): file_sha256(p) for p in sorted(code)}
    source_hashes["scripts/cmp_state.py"] = file_sha256(root / "scripts/cmp_state.py")
    source_hashes["pyproject.toml"] = file_sha256(root / "pyproject.toml")
    source_hashes["cell_eval"] = evaluator.hexdigest()
    train_perts = np.unique(data.meta["pert"][data.train])
    split_counts = {}
    for name, rows in (("train", data.train), ("validation", data.val), ("test", data.test)):
        perts = np.unique(data.meta["pert"][rows])
        split_counts[name] = {"cells": len(rows), "targets": len(perts),
                              "absent_from_training": len(np.setdiff1d(perts, train_perts))}
    controls = data.meta["cell"][data.control]
    train_target_cells = len(data.train) + (len(data.control) if config.include_control_targets else 0)
    cells_per_step = config.sets_per_step * config.set_size
    total_cell_draws = config.max_steps * cells_per_step
    return {
        "config": asdict(config), "versions": versions, "data": identity,
        "feature_sha256": hashlib.sha256(features.numpy().tobytes()).hexdigest(),
        "feature_dim": features.shape[1], "missing_target_indicators": n_missing, "model": initialization,
        "split_counts": split_counts,
        "control_cells": {line: int((controls == i).sum()) for i, line in enumerate(data.vocab["cell_lines"])},
        "training_budget": {
            "include_control_targets": config.include_control_targets,
            "train_target_cells": train_target_cells,
            "cells_per_step": cells_per_step,
            "total_cell_draws": total_cell_draws,
            "expected_perturbed_cell_draws": round(total_cell_draws * len(data.train) / train_target_cells),
            "expected_epochs": round(total_cell_draws / train_target_cells, 2),
        },
        "validation_plan": plan, "code_sha256": source_hashes,
    }


def bind_json(path, expected):
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Run settings differ from {path}. Use a separate run directory.")
    else:
        write_json(path, expected)


def round6_references(archive):
    return {"selected": archive / "test_full_postprocess/metrics",
            "clamp0": archive / "test_full_clamp0/metrics"}


def selection_hashes(run):
    return {"protocol_sha256": file_sha256(run / "protocol.json"),
            "training_sha256": file_sha256(run / "training_complete.json"),
            "selection_sha256": file_sha256(run / "validation/selection.json")}


def require_joint_freeze(run):
    """Also enforce an enrolled study's freeze when called through the individual CLI."""
    study = run.parent / "cmp_state_study"
    design_path = study / "design.json"
    if not design_path.is_file():
        return
    design = json.loads(design_path.read_text())
    runs = {g: run.parent / entry["directory"] for g, entry in design["groups"].items()}
    if run not in runs.values():
        return
    frozen = study / "frozen.json"
    if not frozen.is_file():
        raise ValueError("Run study freeze for all enrolled groups before testing")
    selections = {group: selection_hashes(path) for group, path in runs.items()}
    if json.loads(frozen.read_text()) != {"design": design, "selections": selections}:
        raise ValueError("The joint study design or a frozen group has changed")


def floor_selection(scores, plan):
    thresholds = plan["quality_thresholds"]
    mse_weight = plan["calibration"]["mse_weight"]
    candidates = []
    for floor in plan["floors"]:
        metrics = scores[floor]
        margins = _quality_margins(metrics, thresholds)
        checks = quality_checks(metrics, thresholds)
        shortfall = float(sum(max(0.0, -margin) / max(bound, 1e-12)
                              for margin, bound in margins.values()))
        candidates.append({
            "zero_floor": floor, "metrics": metrics, "checks": checks,
            "shortfall": shortfall,
            "score": selection_score(metrics, mse_weight),
        })
    # The flow selector checks CFG-specific metadata. Rank ST floors by the same
    # margins and selection score without introducing flow-only parameters.
    feasible = [c for c in candidates if all(c["checks"].values())]
    if feasible:
        chosen = max(feasible, key=lambda c: (c["score"], -c["zero_floor"]))
    elif plan.get("allow_validation_shortfall", True):
        chosen = min(candidates, key=lambda c: (c["shortfall"], -c["score"], c["zero_floor"]))
    else:
        raise ValueError("No floor passed every validation check")
    return {"zero_floor": chosen["zero_floor"], "all_checks_passed": bool(feasible),
            "candidates": candidates}


def frozen_samples(model, sets, features, run, split, checkpoint, plan, *, create):
    directory = run / split
    receipt = run / f"{split}_samples.json"
    manifest = directory / "samples.json"
    if receipt.exists():
        if (not receipt.is_file() or not manifest.is_file()
                or json.loads(receipt.read_text()) != {"samples_sha256": file_sha256(manifest)}):
            raise ValueError(f"Frozen {split} samples are missing or their manifest changed in {directory}")
    elif not create or any(directory.glob("floor_*")):
        raise ValueError(f"Missing frozen {split} sample receipt in {run}")
    elif not directory.exists():
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        with stage_directory(run, split) as staging:
            _, _, stats = save_predictions(model, sets, features, split, plan["seed"], staging,
                                          pad_short_sets=plan["pad_short_eval_sets"],
                                          max_value=plan["eval_max_value"])
            write_json(staging / "samples.json", {
                "plan": plan, "raw_stats": stats, "sha256": file_hashes(staging, SAMPLE_FILES),
            })
    samples = checked_samples(directory, sets.data, split, plan, plan["eval_max_value"])
    # Publish an independent digest before the first score. Even loss of the entire
    # split directory or replacement of all its NPYs and manifest cannot trigger a redraw.
    if not receipt.exists():
        write_json(receipt, {"samples_sha256": file_sha256(manifest)})
    return samples


def collect_scores(directory, data, indices, raw, floors, max_value, *, finalized):
    samples_hash = file_sha256(directory / "samples.json")
    scores, evidence = {}, {"samples.json": samples_hash}
    for floor in sorted(set(floors)):
        name = f"floor_{floor:g}"
        folder = directory / name
        identity = {"samples_sha256": samples_hash, "zero_floor": floor, "eval_max_value": max_value}
        if folder.exists() or finalized:
            try:
                scores[floor], hashes = floor_evidence(folder, data, indices, identity)
            except (FileNotFoundError, NotADirectoryError, IsADirectoryError, EOFError,
                    ValueError, TypeError, KeyError) as error:
                if finalized:
                    raise ValueError(f"Finalized scores changed in {folder}") from error
                # The caller owns the run lock. Preserve the rejected cache, including
                # unsealed directories from interrupted older scoring code.
                rejected = directory / f".{name}.rejected-{uuid4().hex}"
                folder.rename(rejected)
                warnings.warn(f"Recomputing {folder} from frozen samples. Rejected cache saved to {rejected} ({error})")
        if floor not in scores:
            with stage_directory(directory, name) as staging:
                score_floor(data, indices, raw, floor, staging, max_value=max_value)
                scores[floor], hashes = floor_evidence(staging, data, indices, identity, publish=True)
        evidence.update({f"{name}/{file}": digest for file, digest in hashes.items()})
    return scores, evidence


def evaluate_stage(action, config, model, sets, features, run, protocol, plan, archive):
    if action not in {"freeze", "test"}:
        raise ValueError(f"Unknown evaluation stage {action!r}")
    complete_training = run / "training_complete.json"
    if not complete_training.exists():
        raise ValueError("Complete STATE training before running freeze or test")
    training = json.loads(complete_training.read_text())
    if training["protocol"] != protocol:
        raise ValueError("Training and scoring protocols differ")
    best = training["best"]
    checkpoint = checked_best(run, best)
    identity = {"protocol": protocol, "checkpoint_sha256": best["sha256"], "step": best["step"],
                "seed": plan["calibration"]["seed"], "pad_short_eval_sets": config.pad_short_eval_sets,
                "eval_max_value": config.eval_max_value}
    directory = run / "validation"
    selection_path = directory / "selection.json"
    frozen = selection_path.is_file()
    if action == "test" and not frozen:
        raise ValueError("Run freeze to score the complete validation split before testing")
    indices, raw, samples = frozen_samples(model, sets, features, run, "validation", checkpoint,
                                           {**identity, "split": "validation"}, create=not frozen)
    scores, evidence = collect_scores(directory, sets.data, indices, raw, plan["floors"],
                                      config.eval_max_value, finalized=frozen)
    selection = {**identity, "raw_stats": samples["raw_stats"], "sha256": evidence, **floor_selection(scores, plan)}
    if frozen and json.loads(selection_path.read_text()) != selection:
        raise ValueError("Frozen checkpoint, validation scores or floor selection has changed")
    if not frozen:
        write_json(selection_path, selection)
    if action == "freeze":
        return selection

    references = round6_references(archive)
    test_plan = {
        **identity, "split": "test", "zero_floor": selection["zero_floor"], "floors": list(plan["floors"]),
        "selection_sha256": file_sha256(selection_path),
        "reference_sha256": {k: file_sha256(v / "results.csv") for k, v in references.items()},
    }
    bind_json(run / "test_plan.json", test_plan)
    return score_frozen_test(config, model, sets, features, run, checkpoint, test_plan, references)


def score_frozen_test(config, model, sets, features, run, checkpoint, test_plan, references):
    directory = run / "test"
    complete = directory / "complete.json"
    finished = complete.is_file()
    indices, raw, samples = frozen_samples(model, sets, features, run, "test", checkpoint, test_plan,
                                           create=not finished)
    scores, evidence = collect_scores(directory, sets.data, indices, raw, test_plan["floors"],
                                      config.eval_max_value, finalized=finished)
    modes = [("selected", test_plan["zero_floor"], references["selected"]),
             ("clamp0", 0.0, references["clamp0"])]
    if 0.05 in scores:
        modes.append(("floor_0p05", 0.05, references["selected"]))
    comparison = directory / "comparison.csv"
    if not finished:
        tables = []
        for mode, floor, reference in modes:
            rows = paired_comparison(sets.data, directory / f"floor_{floor:g}", reference)
            tables.append(rows.assign(comparison=mode, state_floor=floor))
        temporary = comparison.with_suffix(".csv.tmp")
        pd.concat(tables, ignore_index=True).to_csv(temporary, index=False)
        temporary.replace(comparison)
    record = {"plan": test_plan, "raw_stats": samples["raw_stats"],
              "metrics": {mode: scores[floor] for mode, floor, _ in modes},
              "sha256": {**samples["sha256"], **evidence, "comparison.csv": file_sha256(comparison)}}
    if any(file_sha256(path / "results.csv") != test_plan["reference_sha256"][key]
           for key, path in references.items()):
        raise ValueError("An archived round-six reference changed during scoring")
    if finished and json.loads(complete.read_text()) != record:
        raise ValueError("Completed test record differs from the frozen scores or files")
    if not finished:
        write_json(complete, record)
    return record
