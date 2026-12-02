"""Train the official ST forward model with condition-wise energy distance."""
import json
from pathlib import Path
import signal
from time import monotonic

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from ocoot.evaluate import official_metrics
from ocoot.postprocess import selection_score
from ocoot.runtime import atomic_save, file_sha256, log_event
from .artifacts import write_json
from .evaluation import predict, prediction_stats, prepare_for_scoring, validation_energy
from .model import learning_rate_at_step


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
        for key in ("best", "best_val_energy", "final_checkpoint"):
            checked_best(run, record[key])
        return

    use_bf16 = features.is_cuda and config.precision == "bf16-mixed"
    if features.is_cuda and not use_bf16:
        # Match upstream Arc STATE (FP32 with TF32 matmuls on Ampere+ GPUs).
        torch.set_float32_matmul_precision("medium")
    precision = ("bf16-mixed" if use_bf16 else "fp32-tf32") if features.is_cuda else "fp32"

    optimizer = model.configure_optimizers()
    first_step, best, best_val_energy, previous_seconds = 0, None, None, 0.0
    last = run / "last.pt"
    if last.exists():
        saved = torch.load(last, weights_only=True, mmap=True, map_location="cpu")
        if (saved["protocol"] != protocol or saved["world_size"] != ranks.size
                or saved["precision"] != precision):
            raise ValueError("Resume requires the same protocol, training world size and precision")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first_step, best = saved["step"], saved["best"]
        best_val_energy = saved.get("best_val_energy")
        previous_seconds = saved["fit_seconds"]
        if ranks.primary:
            if best is not None:
                checked_best(run, best)
            if best_val_energy is not None:
                checked_best(run, best_val_energy)
        del saved

    network = model
    if ranks.size > 1:
        network = DistributedDataParallel(model, device_ids=[ranks.local_rank])
    per_rank = config.sets_per_step // ranks.size
    shard = slice(ranks.rank * per_rank, (ranks.rank + 1) * per_rank)
    data = sets.data
    validation = data.evaluation_indices("validation", cap=calibration["screen_cap"])

    terminate = [False]
    previous_handlers = {}

    def on_signal(signum, frame):
        terminate[0] = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, on_signal)

    model.train()
    started = monotonic()
    window_start = started
    window_loss = torch.zeros((), device=features.device, dtype=torch.float32)
    window_steps = 0
    window_grad_norms = []
    window_clipped = 0
    interrupted = False
    try:
        for step in range(first_step + 1, config.max_steps + 1):
            lr = learning_rate_at_step(config, step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            treated, basal = sets.training_rows(config.seed, step, config.sets_per_step, config.set_size)
            target_rows = treated[shard]
            batch = sets.inputs(basal[shard], data.meta["pert"][target_rows], features)
            target = torch.from_numpy(data.x[target_rows]).to(features.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(features.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                predictions = network(batch)
            # The upstream ST energy objective with one feature chunk and no auxiliary
            # decoder. Each distance compares two *unpaired sets* in FP32.
            loss = model.loss_fn(predictions.float().reshape_as(target), target).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training energy at step {step}")
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.gradient_clip, error_if_nonfinite=True
            ))
            optimizer.step()

            window_loss += loss.detach().float()
            window_steps += 1
            window_grad_norms.append(grad_norm)
            if grad_norm > config.gradient_clip:
                window_clipped += 1

            stopping = terminate[0]
            if ranks.size > 1:
                stop_flag = torch.tensor(int(stopping), device=features.device, dtype=torch.int32)
                dist.all_reduce(stop_flag)
                stopping = bool(stop_flag.item())

            screen = step % config.validate_every == 0 or step == config.max_steps
            if step == 1 or step % 100 == 0 or screen or stopping:
                if ranks.size > 1:
                    dist.all_reduce(window_loss)
                if ranks.primary:
                    elapsed = max(monotonic() - window_start, 1e-6)
                    steps_per_sec = window_steps / elapsed
                    event = {
                        "stage": "train", "step": step, "lr": lr,
                        "energy": window_loss.item() / (window_steps * ranks.size),
                        "grad_norm_mean": sum(window_grad_norms) / window_steps,
                        "grad_norm_max": max(window_grad_norms),
                        "grad_clip_fraction": window_clipped / window_steps,
                        "steps_per_sec": steps_per_sec,
                        "cells_per_sec": steps_per_sec * config.sets_per_step * config.set_size,
                    }
                    if features.is_cuda:
                        event["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated(features.device) / 1e9, 3)
                    log_event(run / "events.jsonl", event)
                window_loss.zero_()
                window_steps = 0
                window_grad_norms.clear()
                window_clipped = 0
                window_start = monotonic()

            if screen and ranks.primary:
                raw, _ = predict(model, sets, features, validation, calibration["seed"],
                                 pad_short_sets=config.pad_short_eval_sets)
                val_energy = validation_energy(model, data, validation, raw, features.device)
                raw_stats = prediction_stats(raw, max_value=config.eval_max_value)
                scored = prepare_for_scoring(raw, 0.0, max_value=config.eval_max_value)
                scores = official_metrics(data, validation, scored, run / "screen" / f"step_{step}", de=False)
                score = selection_score(scores, calibration["mse_weight"])
                if best is None or score > best["score"]:
                    name = f"checkpoints/step_{step}.pt"
                    atomic_save(model.state_dict(), run / name)
                    best = {"step": step, "score": score, "val_energy": val_energy,
                            "file": name, "sha256": file_sha256(run / name)}
                if best_val_energy is None or val_energy < best_val_energy["val_energy"]:
                    energy_name = f"checkpoints/val_energy_step_{step}.pt"
                    atomic_save(model.state_dict(), run / energy_name)
                    best_val_energy = {"step": step, "val_energy": val_energy, "score": score,
                                       "file": energy_name, "sha256": file_sha256(run / energy_name)}
                log_event(run / "events.jsonl", {
                    "stage": "validation", "step": step, "score": score, "val_energy": val_energy,
                    "metrics": scores, "raw_max": raw_stats["raw_max"],
                    "above_eval_max_count": raw_stats["above_eval_max_count"],
                    "best_step": best["step"], "best_val_energy_step": best_val_energy["step"],
                })
                model.train()
                window_start = monotonic()

            if screen or step % config.save_every == 0 or stopping:
                if ranks.primary:
                    atomic_save({
                        "protocol": protocol, "world_size": ranks.size, "step": step,
                        "precision": precision, "fit_seconds": previous_seconds + monotonic() - started,
                        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "best": best, "best_val_energy": best_val_energy,
                    }, last)
                ranks.barrier()
            if stopping and step < config.max_steps:
                if ranks.primary:
                    log_event(run / "events.jsonl", {"stage": "interrupted", "step": step})
                interrupted = True
                break
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)

    if interrupted:
        return

    if ranks.primary:
        final_name = "checkpoints/final.pt"
        atomic_save(model.state_dict(), run / final_name)
        total_draws = config.max_steps * config.set_size * config.sets_per_step
        expected_perturbed_draws = round(total_draws * len(data.train) / sets.train_target_cells)
        write_json(completed, {
            "protocol": protocol, "step": config.max_steps, "world_size": ranks.size,
            "best": best, "best_val_energy": best_val_energy,
            "final_checkpoint": {"step": config.max_steps, "file": final_name,
                                 "sha256": file_sha256(run / final_name)},
            "device": torch.cuda.get_device_name(features.device) if features.is_cuda else "CPU",
            "precision": precision, "fit_seconds": previous_seconds + monotonic() - started,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "include_control_targets": config.include_control_targets,
            "train_target_cells": sets.train_target_cells,
            "total_cell_draws": total_draws,
            "expected_perturbed_cell_draws": expected_perturbed_draws,
        })
    ranks.barrier()
