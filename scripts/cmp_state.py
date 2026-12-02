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
from ocoot.state_compare.data import CellSets, target_features
from ocoot.state_compare.model import StateConfig, build_state
from ocoot.state_compare.protocol import bind_json, describe_run, evaluate_stage
from ocoot.state_compare.training import train


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "train", "freeze", "test"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cmp_state.yaml")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--run-dir", type=Path, help="Default: runs/cmp_state_<encoding>")
    parser.add_argument("--encoding", choices=("esm2", "onehot"), help="Override perturbation_features")
    args = parser.parse_args()
    config = StateConfig(**yaml.safe_load(args.config.read_text()))
    if args.encoding:
        config = replace(config, perturbation_features=args.encoding)
    run = args.run_dir or ROOT / "runs" / f"cmp_state_{config.perturbation_features}"
    reference = json.loads((ROOT / "configs/repro6_postprocess.json").read_text())
    plan = {
        "floors": reference["floors"], "quality_thresholds": reference["quality_thresholds"],
        "calibration": {k: reference["calibration"][k] for k in ("seed", "mse_weight", "screen_cap")},
    }
    ranks = TrainingRanks()
    if ranks.size > 1 and args.action != "train":
        parser.error("Only train uses torchrun. Launch each evaluation stage with one process.")
    if ranks.size == 1 and not torch.cuda.is_available():
        ranks.device = torch.device("cpu")
    torch.set_num_threads(4)
    data = BenchmarkData(args.data_dir)
    features, n_missing = target_features(data, config.perturbation_features)
    with ranks.initialize() if ranks.device.type == "cuda" and args.action != "audit" else nullcontext():
        manifest = describe_run(config, data, features, n_missing, plan, ROOT) if ranks.primary else None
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
            seed_all(config.seed)
            sets = CellSets(data)
            features = features.to(ranks.device)
            model = build_state(config, len(data.vocab["genes"]), features.shape[1], n_missing).to(ranks.device)
            if args.action == "train":
                train(config, model, sets, features, run, protocol, ranks, plan["calibration"])
            else:
                result = evaluate_stage(args.action, model, sets, features, run, protocol, plan,
                                        ROOT / "archive/repro6")
                print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
