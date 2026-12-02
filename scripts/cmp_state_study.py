"""Run the round-six STATE comparison, freezing every arm before the first test."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import signal
import subprocess

import pandas as pd
import yaml

from ocoot.data import BenchmarkData
from ocoot.runtime import exclusive_run, file_sha256, gpu_command
from ocoot.state_compare.evaluation import paired_comparison
from ocoot.state_compare.model import StateConfig
from ocoot.state_compare.protocol import bind_json, round6_references, selection_hashes


ROOT = Path(__file__).resolve().parents[1]
# Config stem and run directory, in registration order.
GROUPS = {
    "A": ("cmp_state", "cmp_state_onehot"),
    "B": ("cmp_state_esm2", "cmp_state_esm2"),
    "D": ("cmp_state_onehot_matched", "cmp_state_onehot_matched"),
    "C": ("cmp_state_budget", "cmp_state_budget"),
}


def design_for(groups):
    members = {}
    for group in groups:
        stem, output = GROUPS[group]
        config = StateConfig(**yaml.safe_load((ROOT / "configs" / f"{stem}.yaml").read_text()))
        members[group] = {"directory": output, "config": asdict(config)}
    b, d = (members[key]["config"] for key in ("B", "D"))
    if b["perturbation_features"] != "esm2" or d["perturbation_features"] != "onehot":
        raise ValueError("The registered B/D contrast requires ESM2 and one-hot respectively")
    if any(b[key] != d[key] for key in b if key not in {"experiment_name", "perturbation_features"}):
        raise ValueError("B and D require identical training and evaluation settings")
    references = round6_references(ROOT / "archive/repro6")
    return {"groups": members, "primary_encoding_contrast": "B-D, clamp0",
            "round6_reference_sha256": {key: file_sha256(path / "results.csv") for key, path in references.items()},
            "study_script_sha256": file_sha256(Path(__file__))}


def run_stage_command(command):
    # The study PID can receive SIGTERM without its torchrun/worker receiving it.
    # Let the worker finish its checkpoint before releasing the study lock.
    stop = None
    child = None

    def on_signal(signum, frame):
        nonlocal stop
        if stop is None:
            stop = signum
            if child is not None:
                child.send_signal(signum)

    handlers = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        child = subprocess.Popen(command, start_new_session=True)
        if stop is not None:
            child.send_signal(stop)
        status = child.wait()
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    if stop is not None:
        raise SystemExit(128 + stop)
    if status:
        raise subprocess.CalledProcessError(status, command)


def run_group(action, group, runs_root, data_dir, workers=1):
    stem, directory = GROUPS[group]
    arguments = [str(ROOT / "scripts/cmp_state.py"), action, "--config", str(ROOT / "configs" / f"{stem}.yaml"),
                 "--data-dir", str(data_dir), "--run-dir", str(runs_root / directory)]
    command = gpu_command(arguments, workers if action == "train" else 1)
    if action == "audit":
        return json.loads(subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True).stdout)
    run_stage_command(command)


def check_protocols(design, protocols):
    first = protocols["A"]
    for group, record in protocols.items():
        if record["config"] != design["groups"][group]["config"]:
            raise ValueError(f"Run configuration differs from the registered group {group}")
        for key in ("labels_sha256", "expression_sha256"):
            if record["data"][key] != first["data"][key]:
                raise ValueError(f"Round-six data differ in group {group}")
        if any(record[key] != first[key] for key in ("validation_plan", "versions", "code_sha256")):
            raise ValueError(f"Evaluator, environment or implementation differs in group {group}")
    if protocols["B"]["model"]["shared_initialization_sha256"] != protocols["D"]["model"]["shared_initialization_sha256"]:
        raise ValueError("B and D have different shared initial weights")


def snapshot(design, runs):
    records = {}
    protocols = {}
    precisions = set()
    for group, run in runs.items():
        selection = run / "validation/selection.json"
        if not selection.is_file():
            raise ValueError(f"Freeze group {group} before any study test")
        protocols[group] = json.loads((run / "protocol.json").read_text())
        training = json.loads((run / "training_complete.json").read_text())
        if training["world_size"] != design["training_workers"]:
            raise ValueError(f"Training world size differs from the registered design for group {group}")
        precisions.add(training["precision"])
        records[group] = selection_hashes(run)
    check_protocols(design, protocols)
    if len(precisions) != 1:
        raise ValueError("Study groups require the same training precision")
    return {"design": design, "selections": records}


def study_result_hashes(study, runs):
    return {"freeze_sha256": file_sha256(study / "frozen.json"),
            "esm2_vs_onehot_sha256": file_sha256(study / "esm2_vs_onehot.csv"),
            "group_results_sha256": {g: file_sha256(run / "test/complete.json") for g, run in runs.items()}}


def finish_study(study, runs, data_dir):
    records = {group: json.loads((run / "test/complete.json").read_text()) for group, run in runs.items()}
    references = json.loads((study / "frozen.json").read_text())["design"]["round6_reference_sha256"]
    if any(record["plan"]["reference_sha256"] != references for record in records.values()):
        raise ValueError("Study comparisons used different round-six reference scores")
    left, right = records["B"], records["D"]
    if any(left["sha256"][name] != right["sha256"][name] for name in ("indices.npy", "basal_indices.npy")):
        raise ValueError("The encoding contrast requires identical test rows and source control draws")
    table = study / "esm2_vs_onehot.csv"
    if not (study / "complete.json").exists():
        data = BenchmarkData(data_dir)
        rows = []
        for mode, b_floor, d_floor in (
                ("clamp0", 0.0, 0.0), ("selected", left["plan"]["zero_floor"], right["plan"]["zero_floor"]),
                ("floor_0p05", 0.05, 0.05)):
            paired = paired_comparison(data, runs["B"] / f"test/floor_{b_floor:g}",
                                       runs["D"] / f"test/floor_{d_floor:g}", left_name="esm2", right_name="onehot")
            rows.append(paired.assign(comparison=mode, esm2_floor=b_floor, onehot_floor=d_floor))
        temporary = table.with_suffix(".csv.tmp")
        pd.concat(rows, ignore_index=True).to_csv(temporary, index=False)
        temporary.replace(table)
    bind_json(study / "complete.json", study_result_hashes(study, runs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "train", "freeze", "test"))
    parser.add_argument("--include-budget", action="store_true", help="Enroll optional arm C along with A, B, D")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 8), default=4, help="Training processes on one node")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args(argv)
    runs_root, data_dir = args.runs_root.resolve(), args.data_dir.resolve()
    groups = ["A", "B", "D", "C"] if args.include_budget else ["A", "B", "D"]
    design = design_for(groups)
    if args.action == "audit":
        protocols = {group: run_group("audit", group, runs_root, data_dir) for group in groups}
        check_protocols(design, protocols)
        print(json.dumps(protocols, indent=2, ensure_ascii=False))
        return
    runs = {group: runs_root / GROUPS[group][1] for group in groups}
    study = runs_root / "cmp_state_study"
    with exclusive_run(study, "study"):
        design_path, frozen_path = study / "design.json", study / "frozen.json"
        if not frozen_path.exists() and any((run / "test_plan.json").exists() or (run / "test").exists()
                                            for run in runs.values()):
            raise ValueError("Individual testing already started before the joint study freeze")
        if args.action == "test" and not frozen_path.is_file():
            raise ValueError("Run study freeze for all enrolled groups before testing")
        workers = args.workers
        if args.action != "train" and design_path.is_file():
            workers = json.loads(design_path.read_text())["training_workers"]
        design["training_workers"] = workers
        bind_json(design_path, design)
        if frozen_path.exists():
            bind_json(frozen_path, snapshot(design, runs))
        if (study / "complete.json").exists():
            bind_json(study / "complete.json", study_result_hashes(study, runs))
        if args.action == "train":
            for group, run in runs.items():
                run_group("train", group, runs_root, data_dir, args.workers)
                if not (run / "training_complete.json").is_file():
                    raise SystemExit(f"Group {group} interrupted. Repeat study train to resume.")
            return
        # Verify full frozen validation artifacts for every member before testing the first one.
        for group in groups:
            run_group("freeze", group, runs_root, data_dir)
        bind_json(frozen_path, snapshot(design, runs))
        if args.action == "test":
            for group in groups:
                run_group("test", group, runs_root, data_dir)
            finish_study(study, runs, data_dir)


if __name__ == "__main__":
    main()
