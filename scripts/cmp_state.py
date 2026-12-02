"""Audit, train, freeze validation choices, or score the full STATE comparison."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path

import torch
import yaml

from ocoot.data import BenchmarkData
from ocoot.distributed import TrainingRanks
from ocoot.runtime import exclusive_run, file_sha256, seed_all
from ocoot.state_compare.data import CellSets, target_features, target_ids
from ocoot.state_compare.model import StateConfig, build_state, initialization_record
from ocoot.state_compare.protocol import bind_json, describe_run, evaluate_stage, require_joint_freeze
from ocoot.state_compare.training import train


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "train", "freeze", "test"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cmp_state.yaml")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--run-dir", type=Path, help="Default: runs/<config_stem> or runs/cmp_state_<encoding>")
    parser.add_argument("--encoding", choices=("esm2", "onehot"),
                        help="Override perturbation_features (prefer selecting the dedicated YAML config)")
    args = parser.parse_args(argv)
    config = StateConfig(**yaml.safe_load(args.config.read_text()))
    if args.encoding and args.encoding != config.perturbation_features:
        config = replace(config, perturbation_features=args.encoding, experiment_name=None)
    if args.config.stem == "cmp_state":
        default_name = f"cmp_state_{config.perturbation_features}"
    elif args.encoding:
        default_name = f"{args.config.stem}_{config.perturbation_features}"
    else:
        default_name = args.config.stem
    run = args.run_dir or ROOT / "runs" / default_name
    if args.action == "test":
        require_joint_freeze(run.resolve())
    reference = json.loads((ROOT / "configs/repro6_postprocess.json").read_text())
    plan = {
        "floors": reference["floors"], "quality_thresholds": reference["quality_thresholds"],
        "allow_validation_shortfall": True,
        "calibration": {
            "seed": reference["calibration"]["seed"],
            "mse_weight": reference["calibration"]["mse_weight"],
            "screen_cap": None,
        },
    }
    ranks = TrainingRanks()
    if ranks.size > 1 and args.action != "train":
        parser.error("Only train uses torchrun. Launch each evaluation stage with one process.")
    if ranks.size == 1 and not torch.cuda.is_available():
        ranks.device = torch.device("cpu")
    if ranks.device.type == "cuda" and config.precision == "fp32":
        torch.set_float32_matmul_precision("medium")
    torch.set_num_threads(4)
    data = BenchmarkData(args.data_dir)
    features, n_missing = target_features(data, config.perturbation_features,
                                          include_control_targets=config.include_control_targets)
    with ranks.initialize() if ranks.device.type == "cuda" and args.action != "audit" else nullcontext():
        seed_all(config.seed)
        onehot_dim = len(target_ids(data, config.include_control_targets))
        model = build_state(config, len(data.vocab["genes"]), features.shape[1], n_missing,
                            onehot_dim=onehot_dim)
        manifest = (describe_run(config, data, features, n_missing, initialization_record(model), plan, ROOT)
                    if ranks.primary else None)
        if args.action == "audit":
            print(json.dumps(manifest, indent=2, ensure_ascii=False))
            return
        with exclusive_run(run, "state") if ranks.primary else nullcontext():
            protocol_path = run / "protocol.json"
            if ranks.primary:
                if not protocol_path.exists():
                    if args.action != "train":
                        raise ValueError("Train STATE before running validation or test")
                    if any(p.name != "state.lock" for p in run.iterdir()):
                        raise FileExistsError(f"Existing files without a STATE protocol in {run}")
                bind_json(protocol_path, manifest)
            protocol = ranks.from_primary(file_sha256(protocol_path) if ranks.primary else None)
            sets = CellSets(data, include_control_targets=config.include_control_targets)
            features = features.to(ranks.device)
            model.to(ranks.device)
            if args.action == "train":
                train(config, model, sets, features, run, protocol, ranks, plan["calibration"])
            else:
                result = evaluate_stage(args.action, config, model, sets, features, run, protocol, plan,
                                        ROOT / "archive/repro6")
                print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
