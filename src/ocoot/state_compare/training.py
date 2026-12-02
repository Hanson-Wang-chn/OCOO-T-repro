"""Train the official ST forward model with condition-wise energy distance."""
import json
from pathlib import Path
from time import monotonic

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from ocoot.evaluate import official_metrics
from ocoot.postprocess import selection_score
from ocoot.runtime import atomic_save, file_sha256, log_event
from .evaluation import predict


def write_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def checked_best(run, best):
    path = run / best["file"]
    if file_sha256(path) != best["sha256"]:
        raise ValueError(f"Best validation checkpoint has changed: {path}")
    return path


def train(config, model, sets, features, run, protocol, ranks, calibration):
    """The caller holds the run lock on rank zero for the entire fit."""
    run = Path(run)
    if config.sets_per_step % ranks.size:
        raise ValueError("Global sets_per_step must be divisible by the DDP world size")
    completed = run / "training_complete.json"
    if completed.exists():
        record = json.loads(completed.read_text())
        if record["protocol"] != protocol or record["step"] != config.max_steps:
            raise ValueError("Completed training belongs to a different protocol")
        checked_best(run, record["best"])
        return

    optimizer = model.configure_optimizers()
    first_step, best, previous_seconds = 0, None, 0.0
    precision = "bf16-mixed" if features.is_cuda else "fp32"
    last = run / "last.pt"
    if last.exists():
        saved = torch.load(last, weights_only=True, mmap=True, map_location="cpu")
        if (saved["protocol"] != protocol or saved["world_size"] != ranks.size
                or saved["precision"] != precision):
            raise ValueError("Resume requires the same protocol, training world size and precision")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first_step, best = saved["step"], saved["best"]
        previous_seconds = saved["fit_seconds"]
        if best is not None and ranks.primary:
            checked_best(run, best)
        del saved

    network = model
    if ranks.size > 1:
        network = DistributedDataParallel(model, device_ids=[ranks.local_rank])
    per_rank = config.sets_per_step // ranks.size
    shard = slice(ranks.rank * per_rank, (ranks.rank + 1) * per_rank)
    data = sets.data
    validation = data.evaluation_indices("validation", cap=calibration["screen_cap"])
    model.train()
    started = monotonic()
    for step in range(first_step + 1, config.max_steps + 1):
        treated, basal = sets.training_rows(config.seed, step, config.sets_per_step, config.set_size)
        target_rows = treated[shard]
        batch = sets.inputs(basal[shard], data.meta["pert"][target_rows], features)
        target = torch.from_numpy(data.x[target_rows]).to(features.device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(features.device.type, dtype=torch.bfloat16,
                            enabled=features.device.type == "cuda"):
            predictions = network(batch)
        # The upstream ST energy objective with one feature chunk and no auxiliary
        # decoder. Each distance compares two *unpaired sets* in FP32.
        loss = model.loss_fn(predictions.float().reshape_as(target), target).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training energy at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip, error_if_nonfinite=True)
        optimizer.step()

        screen = step % config.validate_every == 0 or step == config.max_steps
        if step == 1 or step % 100 == 0 or screen:
            mean_loss = loss.detach()
            if ranks.size > 1:
                dist.all_reduce(mean_loss)
            if ranks.primary:
                log_event(run / "events.jsonl", {"stage": "train", "step": step,
                                                  "energy": mean_loss.item() / ranks.size})
        if screen and ranks.primary:
            raw, _ = predict(model, sets, features, validation, calibration["seed"])
            scores = official_metrics(data, validation, raw, run / "screen" / f"step_{step}", de=False)
            score = selection_score(scores, calibration["mse_weight"])
            if best is None or score > best["score"]:
                name = f"checkpoints/step_{step}.pt"
                atomic_save(model.state_dict(), run / name)
                best = {"step": step, "score": score, "file": name, "sha256": file_sha256(run / name)}
            log_event(run / "events.jsonl", {"stage": "validation", "step": step,
                                              "score": score, "metrics": scores, "best_step": best["step"]})
            model.train()

        if screen or step % config.save_every == 0:
            if ranks.primary:
                atomic_save({"protocol": protocol, "world_size": ranks.size, "step": step,
                             "precision": precision, "fit_seconds": previous_seconds + monotonic() - started,
                             "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                             "best": best}, last)
            ranks.barrier()

    if ranks.primary:
        write_json(completed, {
            "protocol": protocol, "step": config.max_steps, "world_size": ranks.size, "best": best,
            "device": torch.cuda.get_device_name(features.device) if features.is_cuda else "CPU",
            "precision": precision, "fit_seconds": previous_seconds + monotonic() - started,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "perturbed_cell_draws": config.max_steps * config.set_size * config.sets_per_step,
        })
    ranks.barrier()
