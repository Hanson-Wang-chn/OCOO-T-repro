import json
import math
from pathlib import Path
import signal
from dataclasses import asdict, replace
from contextlib import redirect_stdout
import io
import runpy

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from ocoot.data import BenchmarkData
from ocoot.distributed import TrainingRanks
from ocoot.evaluate import METRICS
from ocoot.postprocess import DEFAULT_THRESHOLDS
from ocoot.runtime import file_sha256
from ocoot.state_compare.artifacts import SCORE_FILES, floor_evidence
from ocoot.state_compare.data import CellSets, round6_identity, target_features
from ocoot.state_compare.evaluation import (
    paired_comparison, predict, prediction_stats, prepare_for_scoring, score_floor, validation_energy,
)
from ocoot.state_compare.model import StateConfig, build_state, learning_rate_at_step
from ocoot.state_compare.protocol import evaluate_stage, floor_selection
from ocoot.state_compare.training import train


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def panel(tmp_path):
    # Interleave rows, cross-context holdouts, globally unseen targets, unequal group sizes.
    rng = np.random.default_rng(421)
    n_genes = 32
    groups = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 2), (0, 1, 3),
              (1, 0, 2), (1, 0, 4), (2, 0, 3), (2, 0, 5), (2, 0, 6),
              (3, 0, 7), (3, 1, 7)]
    metadata, expressions = [], []
    for split, cell, pert in groups:
        n = 65 + pert if split != 3 else 180
        counts = rng.poisson(3 + cell, (n, n_genes))
        if split != 3:
            counts[:, pert::3] //= 3
            counts[:, (pert + 1)::3] += 4
        x = np.log1p(counts * (1000 / counts.sum(axis=1, keepdims=True)))
        metadata.extend([(split, cell, pert)] * n)
        expressions.extend(x)
    order = rng.permutation(len(metadata))
    split, cell, pert = np.array(metadata)[order].T
    genes = [f"G{i}" for i in range(n_genes)]
    targets = [f"T{i}" for i in range(7)] + ["non-targeting"]
    vocab = {"genes": genes, "all_genes": targets + genes, "cell_lines": ["L0", "L1"]}
    np.save(tmp_path / "expression.npy", np.array(expressions, dtype=np.float32)[order])
    np.savez(tmp_path / "metadata.npz", split=split, cell=cell, pert=pert,
             gene_indices=np.arange(len(targets), len(targets) + n_genes))
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    return BenchmarkData(tmp_path)


PLAN = {"floors": [0.0, 0.05], "quality_thresholds": DEFAULT_THRESHOLDS, "allow_validation_shortfall": True,
        "calibration": {"seed": 4242, "mse_weight": 10.0, "screen_cap": None}}
TINY = StateConfig(
    "onehot", 42, 8, 4, 16, 32, 1, 2, 8, 0.001, 10.0, 2, 1, 1,
    include_control_targets=True, lr_schedule="constant", warmup_steps=0,
    min_lr_ratio=0.0, precision="fp32", pad_short_eval_sets=True, eval_max_value=14.0,
)


class FakeStateModel(torch.nn.Module):
    """Minimal deterministic set-equivariant stand-in with the upstream STATE interface."""

    def __init__(self, n_genes, pert_dim, hidden_dim, set_size, lr):
        super().__init__()
        self.cell_sentence_len = set_size
        self.lr = lr
        self.basal_encoder = torch.nn.Linear(n_genes, hidden_dim)
        self.pert_encoder = torch.nn.Linear(pert_dim, hidden_dim)
        self.project_out = torch.nn.Linear(hidden_dim, n_genes)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def loss_fn(self, pred, target):
        # Unpaired set energy distance: E||X-Y|| - 0.5 E||X-X'|| - 0.5 E||Y-Y'||
        d_xy = torch.cdist(pred, target).mean(dim=(1, 2))
        d_xx = torch.cdist(pred, pred).mean(dim=(1, 2))
        d_yy = torch.cdist(target, target).mean(dim=(1, 2))
        return d_xy - 0.5 * d_xx - 0.5 * d_yy

    def forward(self, batch, padded=True):
        if padded:
            basal = batch["ctrl_cell_emb"].reshape(-1, self.cell_sentence_len, self.basal_encoder.in_features)
            pert = batch["pert_emb"].reshape(-1, self.cell_sentence_len, self.pert_encoder.in_features)
        else:
            basal = batch["ctrl_cell_emb"].reshape(1, -1, self.basal_encoder.in_features)
            pert = batch["pert_emb"].reshape(1, -1, self.pert_encoder.in_features)
        h = self.basal_encoder(basal) + self.pert_encoder(pert)
        context = h.mean(dim=1, keepdim=True)
        out = torch.relu(self.project_out(h + 0.1 * context))
        return out.reshape(-1, self.project_out.out_features)


def test_shipped_configs_validate_cleanly():
    for name in ("cmp_state.yaml", "cmp_state_esm2.yaml", "cmp_state_onehot_matched.yaml", "cmp_state_budget.yaml"):
        cfg = StateConfig(**yaml.safe_load((ROOT / "configs" / name).read_text()))
        assert cfg.sets_per_step == 64
        assert cfg.precision == "fp32"
        assert cfg.pad_short_eval_sets is True
        assert cfg.eval_max_value == 14.0
    b = yaml.safe_load((ROOT / "configs/cmp_state_esm2.yaml").read_text())
    d = yaml.safe_load((ROOT / "configs/cmp_state_onehot_matched.yaml").read_text())
    assert {key for key in b if b[key] != d[key]} == {"experiment_name", "perturbation_features"}
    assert yaml.safe_load((ROOT / "configs/cmp_state.yaml").read_text())["experiment_name"] == "第六轮无批次条件的 ST-HVG 基线"


def test_lr_schedule_constant_and_cosine_with_warmup():
    const_cfg = StateConfig("onehot", 42, 64, 64, 328, 3072, 8, 12, 64, 1e-3, 10.0, 100, 10, 10,
                            lr_schedule="constant", warmup_steps=10)
    assert math.isclose(learning_rate_at_step(const_cfg, 1), 1e-4)
    assert math.isclose(learning_rate_at_step(const_cfg, 10), 1e-3)
    assert math.isclose(learning_rate_at_step(const_cfg, 100), 1e-3)

    cos_cfg = StateConfig("esm2", 42, 64, 64, 328, 3072, 8, 12, 64, 1e-4, 10.0, 100, 10, 10,
                          lr_schedule="cosine", warmup_steps=20, min_lr_ratio=0.1)
    assert math.isclose(learning_rate_at_step(cos_cfg, 1), 1e-4 / 20)
    assert math.isclose(learning_rate_at_step(cos_cfg, 20), 1e-4)
    assert math.isclose(learning_rate_at_step(cos_cfg, 60), 1e-4 * 0.55)
    assert math.isclose(learning_rate_at_step(cos_cfg, 100), 1e-4 * 0.1)


def test_sampling_uses_only_allowed_train_targets_and_matched_controls(panel):
    sets_pert = CellSets(panel, include_control_targets=False)
    treated, basal = sets_pert.training_rows(42, 10, 32, 64)
    np.testing.assert_array_equal(treated, sets_pert.training_rows(42, 10, 32, 64)[0])
    assert np.all(panel.meta["split"][treated] == 0)
    assert np.all(panel.meta["split"][basal] == 3)
    np.testing.assert_array_equal(panel.meta["cell"][treated], panel.meta["cell"][basal])
    for field in ("cell", "pert"):
        values = panel.meta[field][treated]
        assert np.all(values == values[:, :1])
    assert not np.array_equal(treated, sets_pert.training_rows(42, 11, 32, 64)[0])

    sets_with_ctrl = CellSets(panel, include_control_targets=True)
    treated_c, basal_c = sets_with_ctrl.training_rows(42, 10, 64, 64)
    assert np.all(np.isin(panel.meta["split"][treated_c], (0, 3)))
    assert np.any(panel.meta["split"][treated_c] == 3)
    assert np.all(panel.meta["split"][basal_c] == 3)
    np.testing.assert_array_equal(panel.meta["cell"][treated_c], panel.meta["cell"][basal_c])
    with pytest.raises(ValueError, match="split"):
        round6_identity(panel)


def test_both_target_encodings_preserve_unseen_missing_and_control_identities(panel):
    onehot_no_ctrl, extra = target_features(panel, "onehot", include_control_targets=False)
    assert extra == 0 and onehot_no_ctrl.shape[1] == 7
    torch.testing.assert_close(onehot_no_ctrl[:7], torch.eye(7))
    assert onehot_no_ctrl[7].count_nonzero() == 0

    onehot_with_ctrl, extra = target_features(panel, "onehot", include_control_targets=True)
    assert extra == 0 and onehot_with_ctrl.shape[1] == 8
    torch.testing.assert_close(onehot_with_ctrl[:8], torch.eye(8))

    esm = torch.ones(len(panel.vocab["all_genes"]), 5120)
    missing = torch.zeros(len(esm), dtype=torch.bool)
    missing[[0, 1, 7]] = True
    torch.save({"embeddings": esm, "missing": missing}, panel.path / "embeddings.pt")
    features_no_ctrl, extra_no_ctrl = target_features(panel, "esm2", include_control_targets=False)
    assert extra_no_ctrl == 2  # Control has no target encoding when excluded.
    torch.testing.assert_close(features_no_ctrl[:2, -2:], torch.eye(2))
    assert features_no_ctrl[2:, -2:].count_nonzero() == 0

    features_with_ctrl, extra_with_ctrl = target_features(panel, "esm2", include_control_targets=True)
    assert extra_with_ctrl == 3  # Two missing targets plus non-targeting control.
    torch.testing.assert_close(features_with_ctrl[:, :5120], esm)
    torch.testing.assert_close(features_with_ctrl[[0, 1, 7], -3:], torch.eye(3))
    assert features_with_ctrl[2:7, -3:].count_nonzero() == 0


def test_prediction_pads_short_sets_avoids_duplicate_controls_and_isolates_heldout(panel):
    features, _ = target_features(panel, "onehot", include_control_targets=True)
    seen_lengths = []

    class Probe(torch.nn.Module):
        cell_sentence_len = 16

        def forward(self, batch, padded):
            assert set(batch) == {"ctrl_cell_emb", "pert_emb"}
            targets = batch["pert_emb"].argmax(-1)
            assert targets.unique().numel() == 1 and not padded
            seen_lengths.append(len(targets))
            return batch["ctrl_cell_emb"] + targets[:, None]

    model = Probe()
    sets = CellSets(panel, include_control_targets=True)
    panel.x = np.array(panel.x)
    panel.x[panel.test] = np.nan
    indices = panel.test[::-1]

    # Padded mode: every forward call sees exact set_size == 16 and no duplicate controls per pert.
    prediction, basal = predict(model, sets, features, indices, 4242, pad_short_sets=True)
    assert seen_lengths and all(length == 16 for length in seen_lengths)
    expected = panel.x[basal] + panel.meta["pert"][indices, None].astype(np.float32)
    np.testing.assert_array_equal(prediction, expected)
    np.testing.assert_array_equal(basal, predict(model, sets, features, indices, 4242, pad_short_sets=True)[1])
    assert np.all(panel.meta["split"][basal] == 3)
    for target in np.unique(panel.meta["pert"][indices]):
        mask = panel.meta["pert"][indices] == target
        assert len(np.unique(basal[mask])) == int(mask.sum())

    # Unpadded mode: final remainder chunks run with their shorter real length.
    seen_lengths.clear()
    pred_unpadded, basal_unpadded = predict(model, sets, features, indices, 4242, pad_short_sets=False)
    assert any(length < 16 for length in seen_lengths)
    expected_unpadded = panel.x[basal_unpadded] + panel.meta["pert"][indices, None].astype(np.float32)
    np.testing.assert_array_equal(pred_unpadded, expected_unpadded)


def test_prepare_for_scoring_clips_upper_outliers_and_reports_stats():
    raw = np.array([[0.0, 0.02, 1.5, 16.2]], dtype=np.float32)
    stats = prediction_stats(raw, max_value=14.0)
    assert stats["above_eval_max_count"] == 1
    assert math.isclose(stats["raw_max"], 16.2, rel_tol=1e-6)

    scored_0 = prepare_for_scoring(raw, 0.0, max_value=14.0)
    scored_05 = prepare_for_scoring(raw, 0.05, max_value=14.0)
    assert scored_0.dtype == np.float32 and scored_05.dtype == np.float32
    np.testing.assert_allclose(scored_0, [[0.0, 0.02, 1.5, 14.0]], rtol=0, atol=1e-6)
    np.testing.assert_allclose(scored_05, [[0.0, 0.0, 1.5, 14.0]], rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="eval_max_value"):
        prepare_for_scoring(raw, 0.0, max_value=15.0)


def test_floor_policy_uses_shortfall_fallback_when_non_de_check_misses():
    strong = dict.fromkeys(METRICS.values(), 1.0)
    strong.update(PDCorr=0.42, MSE=0.007, MAE=0.056, PDS_L1=0.80, PDS_L2=0.81, PDS_cos=0.75,
                  DEOver=0.22, DEPrec=0.21, DirAgr=0.80)
    # Feasible candidate always beats infeasible candidate.
    res = floor_selection({0.0: {**strong, "DEPrec": 0.10, "PDCorr": 0.44}, 0.05: strong}, PLAN)
    assert res["zero_floor"] == 0.05 and res["all_checks_passed"] is True

    # Realistic STATE case: PDS_cos=0.68 misses min_val_pds_each=0.70 on BOTH floors,
    # floor=0.0 has slightly higher PDCorr+PDS-10*MSE, but fails DEPrec severely (0.10 vs 0.21).
    # Shortfall fallback must pick floor=0.05 rather than ignoring DE metrics.
    state_floor0 = {**strong, "PDS_cos": 0.68, "PDCorr": 0.422, "DEPrec": 0.10, "DEOver": 0.17}
    state_floor05 = {**strong, "PDS_cos": 0.68, "PDCorr": 0.418, "DEPrec": 0.21, "DEOver": 0.22}
    res_shortfall = floor_selection({0.0: state_floor0, 0.05: state_floor05}, PLAN)
    assert res_shortfall["zero_floor"] == 0.05 and res_shortfall["all_checks_passed"] is False

    # Equal shortfall ties break by score, then prefer 0.0.
    weak = dict.fromkeys(METRICS.values(), 0.0)
    weak["PDCorr"] = 0.8
    assert floor_selection({0.0: weak, 0.05: weak}, PLAN)["zero_floor"] == 0.0
    legacy_plan = {k: v for k, v in PLAN.items() if k != "allow_validation_shortfall"}
    assert floor_selection({0.0: weak, 0.05: weak}, legacy_plan)["zero_floor"] == 0.0
    with pytest.raises(ValueError, match="No floor passed"):
        floor_selection({0.0: weak, 0.05: weak}, {**PLAN, "allow_validation_shortfall": False})


def test_paired_report_joins_targets_and_counts_only_finite_pairs(panel, tmp_path):
    labels = ["T3", "T5", "T6"]
    state_scores = pd.DataFrame(dict.fromkeys(METRICS, [10.0, 20.0, np.nan]), index=labels)
    reference = pd.DataFrame(dict.fromkeys(METRICS, [4.0, np.nan, 50.0]), index=labels)
    paths = [tmp_path / "state", tmp_path / "ocoot"]
    for frame, path in zip((state_scores, reference.iloc[::-1]), paths):
        path.mkdir()
        frame.to_csv(path / "results.csv", index_label="perturbation")
    report = paired_comparison(panel, *paths)
    row = report.query("subset == 'all' and metric == 'MSE'").iloc[0]
    assert (row.n_targets, row.n_state, row.n_ocoot, row.n_paired) == (3, 2, 2, 1)
    assert row.state == 15 and row.ocoot_repro6 == 27
    assert row.state_minus_ocoot_paired == row.ci_low == row.ci_high == 6
    reference.iloc[:2].to_csv(paths[1] / "results.csv", index_label="perturbation")
    with pytest.raises(ValueError, match="Incomplete"):
        paired_comparison(panel, *paths)


def _run_end_to_end_pipeline(panel, tmp_path, monkeypatch, cfg, make_model):
    ranks = TrainingRanks()
    ranks.device = torch.device("cpu")
    sets = CellSets(panel, include_control_targets=cfg.include_control_targets)
    features, _ = target_features(panel, cfg.perturbation_features,
                                  include_control_targets=cfg.include_control_targets)

    # Interrupt cleanly via SIGTERM on step 1 and verify exact deterministic resume.
    run = tmp_path / "resume"
    run.mkdir()
    original_draw = sets.training_rows

    def send_sigterm_on_step_1(seed, step, n_sets, set_size):
        out = original_draw(seed, step, n_sets, set_size)
        if step == 1:
            signal.raise_signal(signal.SIGTERM)
        return out

    with monkeypatch.context() as patch:
        patch.setattr(sets, "training_rows", send_sigterm_on_step_1)
        train(cfg, make_model(features.shape[1]), sets, features, run, "fixture", ranks, PLAN["calibration"])
    assert (run / "last.pt").is_file()
    assert not (run / "training_complete.json").exists()

    resumed = make_model(features.shape[1])
    train(cfg, resumed, sets, features, run, "fixture", ranks, PLAN["calibration"])
    assert (run / "training_complete.json").is_file()
    assert (run / "checkpoints/final.pt").is_file()
    completion = json.loads((run / "training_complete.json").read_text())
    assert (run / completion["best_val_energy"]["file"]).is_file()

    reference_run = tmp_path / "uninterrupted"
    reference_run.mkdir()
    reference_model = make_model(features.shape[1])
    train(cfg, reference_model, sets, features, reference_run, "fixture", ranks, PLAN["calibration"])
    for key, value in resumed.state_dict().items():
        torch.testing.assert_close(value, reference_model.state_dict()[key], atol=0, rtol=0)
    ref_completion = json.loads((reference_run / "training_complete.json").read_text())
    assert completion["best"]["step"] == ref_completion["best"]["step"]
    assert completion["best_val_energy"]["step"] == ref_completion["best_val_energy"]["step"]

    events = [json.loads(line) for line in (reference_run / "events.jsonl").read_text().splitlines()]
    train_events = [e for e in events if e["stage"] == "train"]
    val_events = [e for e in events if e["stage"] == "validation"]
    assert train_events and {"lr", "energy", "grad_norm_mean", "grad_norm_max", "grad_clip_fraction"} <= set(train_events[0])
    assert val_events and {"val_energy", "raw_max", "above_eval_max_count", "best_val_energy_step"} <= set(val_events[0])

    # Confirm validation_energy rejects test rows.
    with pytest.raises(ValueError, match="validation"):
        validation_energy(resumed, panel, panel.test, np.zeros((len(panel.test), 32), dtype=np.float32),
                          torch.device("cpu"))

    archive = tmp_path / "reference"
    with pytest.raises(ValueError, match="freeze"):
        evaluate_stage("test", cfg, resumed, sets, features, run, "fixture", PLAN, archive)

    def interrupt_second_floor(data, indices, raw, floor, directory, **kwargs):
        if floor == 0.05:
            raise InterruptedError("synthetic DE interruption")
        return score_floor(data, indices, raw, floor, directory, **kwargs)

    def remaining_floor(data, indices, raw, floor, directory, **kwargs):
        assert floor == 0.05, "Rescored an already verified floor"
        return score_floor(data, indices, raw, floor, directory, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr("ocoot.state_compare.protocol.score_floor", interrupt_second_floor)
        with pytest.raises(InterruptedError):
            evaluate_stage("freeze", cfg, resumed, sets, features, run, "fixture", PLAN, archive)
    assert not (run / "validation/selection.json").exists()
    manifest_hash = file_sha256(run / "validation/floor_0/manifest.json")
    with monkeypatch.context() as patch:
        patch.setattr("ocoot.state_compare.protocol.score_floor", remaining_floor)
        patch.setattr("ocoot.state_compare.protocol.save_predictions",
                      lambda *args, **kwargs: pytest.fail("Regenerated frozen validation samples"))
        selection = evaluate_stage("freeze", cfg, resumed, sets, features, run, "fixture", PLAN, archive)
    assert selection["sha256"]["floor_0/manifest.json"] == manifest_hash
    assert len(selection["candidates"]) == 2
    assert "raw_stats" in selection and "all_checks_passed" in selection
    assert all(set(c["metrics"]) == set(METRICS.values()) and "shortfall" in c for c in selection["candidates"])

    targets = np.array(panel.vocab["all_genes"])[np.unique(panel.meta["pert"][panel.test])]
    baseline = pd.DataFrame(0.3, index=targets, columns=list(METRICS))
    baseline.index.name = "perturbation"
    baseline.loc["T5", "de_direction_match"] = np.nan
    for name in ("test_full_postprocess", "test_full_clamp0"):
        directory = archive / name / "metrics"
        directory.mkdir(parents=True)
        baseline.iloc[::-1].to_csv(directory / "results.csv")

    with monkeypatch.context() as patch:
        patch.setattr("ocoot.state_compare.protocol.score_floor", interrupt_second_floor)
        with pytest.raises(InterruptedError, match="synthetic DE interruption"):
            evaluate_stage("test", cfg, resumed, sets, features, run, "fixture", PLAN, archive)
    assert (run / "test/samples.json").is_file()
    assert not (run / "test/complete.json").exists()
    # The run-level receipt survives loss of the entire unfinished split. Neither
    # that loss nor replacement of its manifest may silently authorize new samples.
    lost = run / "displaced_test"
    (run / "test").rename(lost)
    with pytest.raises(ValueError, match="Frozen test samples are missing"):
        evaluate_stage("test", cfg, resumed, sets, features, run, "fixture", PLAN, archive)
    assert not (run / "test").exists()
    lost.rename(run / "test")
    samples_path = run / "test/samples.json"
    published = samples_path.read_bytes()
    samples_path.write_bytes(published + b"\n")
    with pytest.raises(ValueError, match="manifest changed"):
        evaluate_stage("test", cfg, resumed, sets, features, run, "fixture", PLAN, archive)
    samples_path.write_bytes(published)
    floor_dir = run / "test/floor_0"
    summary_path = floor_dir / "summary.json"
    original = json.loads(summary_path.read_text())
    original_hash = file_sha256(run / "test/prediction_raw.npy")
    summary_path.write_text(json.dumps({**original, "MSE": original["MSE"] + 100}))
    # Even a stale summary with correspondingly updated file hashes cannot pass
    # the semantic check; compare all nine means to the per-target CSV.
    manifest_path = floor_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    identity = {key: value for key, value in manifest.items() if key != "sha256"}
    manifest["sha256"]["summary.json"] = file_sha256(summary_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="per-perturbation"):
        floor_evidence(floor_dir, panel, panel.test, identity)
    with monkeypatch.context() as patch:
        patch.setattr("ocoot.state_compare.protocol.score_floor", interrupt_second_floor)
        patch.setattr("ocoot.state_compare.protocol.save_predictions",
                      lambda *args, **kwargs: pytest.fail("Regenerated frozen test samples"))
        with pytest.warns(UserWarning, match="Recomputing"), pytest.raises(InterruptedError):
            evaluate_stage("test", cfg, resumed, sets, features, run, "fixture", PLAN, archive)
    assert json.loads(summary_path.read_text()) == pytest.approx(original, abs=1e-10)
    assert len(list((run / "test").glob(".floor_0.rejected-*"))) == 1
    repaired_manifest = file_sha256(manifest_path)
    assert set(json.loads(manifest_path.read_text())["sha256"]) == set(SCORE_FILES)
    with pytest.raises(ValueError, match="Score manifest"):
        floor_evidence(floor_dir, panel, panel.test, {**identity, "zero_floor": 0.05})

    with monkeypatch.context() as patch:
        patch.setattr("ocoot.state_compare.protocol.save_predictions",
                      lambda *args, **kwargs: pytest.fail("Regenerated frozen test samples"))
        patch.setattr("ocoot.state_compare.protocol.score_floor", remaining_floor)
        result = evaluate_stage("test", cfg, resumed, sets, features, run, "fixture", PLAN, archive)
    assert file_sha256(run / "test/prediction_raw.npy") == original_hash
    assert result["sha256"]["floor_0/manifest.json"] == repaired_manifest
    assert set(result["metrics"]) == {"selected", "clamp0", "floor_0p05"}
    assert set(result["metrics"]["selected"]) == set(METRICS.values())
    np.testing.assert_array_equal(np.load(run / "test/indices.npy"), panel.test)
    counts = json.loads((run / "test/floor_0/population_counts.json").read_text())
    assert counts == {"generated_cells": len(panel.test), "real_perturbed_cells": len(panel.test),
                      "shared_real_controls": len(sets.controls[0])}
    table = pd.read_csv(run / "test/comparison.csv")
    assert len(table) == 3 * 3 * 9
    assert set(table["comparison"]) == {"selected", "clamp0", "floor_0p05"}
    unseen = table.query("subset == 'globally_unseen' and metric == 'DirAgr'")
    assert (unseen.n_targets == 2).all() and (unseen.n_paired <= 1).all()
    assert evaluate_stage("test", cfg, resumed, sets, features, run, "fixture", PLAN, archive) == result
    summary_copy = summary_path.read_bytes()
    summary_path.write_text(json.dumps({**original, "MSE": 100.0}))
    with pytest.raises(ValueError, match="Finalized scores changed"):
        evaluate_stage("test", cfg, resumed, sets, features, run, "fixture", PLAN, archive)
    summary_path.write_bytes(summary_copy)
    completion_path = run / "test/complete.json"
    record = json.loads(completion_path.read_text())
    record["metrics"]["clamp0"]["MSE"] += 100
    completion_path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Completed test record"):
        evaluate_stage("test", cfg, resumed, sets, features, run, "fixture", PLAN, archive)
    completion_path.write_text(json.dumps(result))

    path = run / "validation/selection.json"
    path.write_text(json.dumps({**selection, "step": 123}))
    with pytest.raises(ValueError, match="changed"):
        evaluate_stage("test", cfg, resumed, sets, features, run, "fixture", PLAN, archive)


def test_full_pipeline_with_local_mock_model_and_real_cell_eval(panel, tmp_path, monkeypatch):
    cfg = StateConfig(
        "onehot", 42, 8, 4, 16, 32, 1, 2, 8, 0.001, 10.0, 2, 1, 1,
        include_control_targets=True, lr_schedule="cosine", warmup_steps=1,
        min_lr_ratio=0.1, precision="fp32", pad_short_eval_sets=True, eval_max_value=14.0,
    )

    def make_model(pert_dim):
        torch.manual_seed(cfg.seed)
        return FakeStateModel(len(panel.vocab["genes"]), pert_dim, cfg.hidden_dim, cfg.set_size, cfg.learning_rate)

    _run_end_to_end_pipeline(panel, tmp_path, monkeypatch, cfg, make_model)


def test_pinned_backbone_is_set_equivariant_and_loss_matches_upstream(monkeypatch):
    pytest.importorskip("state.tx.models.state_transition")
    torch.manual_seed(5)
    model = build_state(TINY, 32, 7, 0).eval()
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: None)
    batch = {"ctrl_cell_emb": torch.rand(2, 8, 32),
             "pert_emb": torch.rand(2, 1, 7).expand(2, 8, 7),
             "pert_cell_emb": torch.rand(2, 8, 32)}
    prediction = model(batch).view(2, 8, 32)
    order = torch.randperm(8)
    permuted = {k: v[:, order] for k, v in batch.items()}
    torch.testing.assert_close(model(permuted).view_as(prediction), prediction[:, order])
    energy = model.loss_fn(prediction, batch["pert_cell_emb"][:, order]).mean()
    torch.testing.assert_close(energy, model.training_step(batch, 0))


def test_upstream_train_resume_validation_and_frozen_test(panel, tmp_path, monkeypatch):
    pytest.importorskip("state.tx.models.state_transition")

    def make_model(pert_dim):
        torch.manual_seed(TINY.seed)
        return build_state(TINY, len(panel.vocab["genes"]), pert_dim, 0)

    _run_end_to_end_pipeline(panel, tmp_path, monkeypatch, TINY, make_model)


def test_encodings_start_with_identical_shared_parameters():
    pytest.importorskip("state.tx.models.state_transition")
    torch.manual_seed(42)
    onehot = build_state(TINY, 32, 8, 0, onehot_dim=8)
    torch.manual_seed(42)
    esm2 = build_state(replace(TINY, perturbation_features="esm2"), 32, 18, 2, onehot_dim=8)
    for name, value in onehot.state_dict().items():
        if name != "pert_encoder.0.weight":
            torch.testing.assert_close(esm2.state_dict()[name], value, atol=0, rtol=0)
    assert esm2.pert_encoder[0].weight.shape == (TINY.hidden_dim, 18)
    assert esm2.pert_encoder[0].weight[:, -2:].count_nonzero() == 0


def test_study_freezes_all_groups_and_reports_direct_encoding_contrast(panel, tmp_path, monkeypatch):
    """Exercise both CLI entry points with real native STATE/Cell Eval and only synthetic cells."""
    pytest.importorskip("state.tx.models.state_transition")
    study = runpy.run_path(str(ROOT / "scripts/cmp_state_study.py"))["main"]
    single = runpy.run_path(str(ROOT / "scripts/cmp_state.py"))["main"]
    repo = tmp_path / "repo"
    runs = tmp_path / "runs"
    configs = repo / "configs"
    configs.mkdir(parents=True)
    (repo / "paper").symlink_to(ROOT / "paper", target_is_directory=True)
    (repo / "scripts").symlink_to(ROOT / "scripts", target_is_directory=True)
    (repo / "pyproject.toml").symlink_to(ROOT / "pyproject.toml")
    (configs / "repro6_postprocess.json").write_bytes((ROOT / "configs/repro6_postprocess.json").read_bytes())
    groups = study.__globals__["GROUPS"]
    for group, (stem, _) in groups.items():
        config = replace(TINY, experiment_name=group, include_control_targets=group != "C",
                         perturbation_features="esm2" if group == "B" else "onehot",
                         lr_schedule="cosine" if group in ("B", "D") else "constant")
        (configs / f"{stem}.yaml").write_text(yaml.safe_dump(asdict(config)))
    torch.manual_seed(7)
    esm = torch.randn(len(panel.vocab["all_genes"]), 5120)
    missing = torch.zeros(len(esm), dtype=torch.bool)
    missing[[0, 7]] = True
    torch.save({"embeddings": esm, "missing": missing}, panel.path / "embeddings.pt")
    labels = np.asarray(panel.vocab["all_genes"])[np.unique(panel.meta["pert"][panel.test])]
    for folder in ("test_full_postprocess", "test_full_clamp0"):
        out = repo / "archive/repro6" / folder / "metrics"
        out.mkdir(parents=True)
        pd.DataFrame(0.3, index=labels, columns=list(METRICS)).to_csv(out / "results.csv", index_label="perturbation")

    monkeypatch.setattr("ocoot.state_compare.protocol.round6_identity",
                        lambda *args: {"labels_sha256": "fixture", "expression_sha256": "fixture"})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(study.__globals__, "ROOT", repo)
    monkeypatch.setitem(single.__globals__, "ROOT", repo)
    calls = []

    def run_locally(action, group, runs_root, data_dir, workers=1):
        calls.append((action, group))
        stem, directory = groups[group]
        with redirect_stdout(io.StringIO()) as output:
            single([action, "--config", str(configs / f"{stem}.yaml"), "--data-dir", str(data_dir),
                    "--run-dir", str(runs_root / directory)])
        if action == "audit":
            return json.loads(output.getvalue())

    monkeypatch.setitem(study.__globals__, "run_group", run_locally)
    args = ["--runs-root", str(runs), "--data-dir", str(panel.path), "--workers", "1"]
    with redirect_stdout(io.StringIO()):
        study(["audit", "--include-budget", *args])
    assert not runs.exists()
    with pytest.raises(ValueError, match="freeze"):
        study(["test", *args])
    study(["train", "--include-budget", *args])
    run_locally("freeze", "A", runs, panel.path)
    with pytest.raises(ValueError, match="study freeze"):
        single(["test", "--config", str(configs / "cmp_state.yaml"), "--run-dir", str(runs / groups["A"][1]),
                "--data-dir", str(panel.path)])
    assert not (runs / groups["A"][1] / "test_plan.json").exists()
    with pytest.raises(ValueError, match="differ"):
        study(["train", "--include-budget", *args, "--workers", "2"])
    with pytest.raises(ValueError, match="differ"):
        study(["freeze", *args])
    assert not any(action == "test" for action, _ in calls)
    study(["freeze", "--include-budget", *args])
    study_dir = runs / "cmp_state_study"
    assert set(json.loads((study_dir / "frozen.json").read_text())["selections"]) == set(groups)
    # A bad late member must fail preflight before any member's test is started.
    later_floor = runs / groups["D"][1] / "validation/floor_0/results.csv"
    original = later_floor.read_bytes()
    later_floor.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="Finalized"):
        study(["test", "--include-budget", *args])
    assert not any(action == "test" for action, _ in calls)
    later_floor.write_bytes(original)
    study(["test", "--include-budget", *args])
    contrast = pd.read_csv(study_dir / "esm2_vs_onehot.csv")
    assert len(contrast) == 81
    paths = [runs / groups[key][1] / "test/floor_0/results.csv" for key in ("B", "D")]
    b, d = (pd.read_csv(path).set_index("perturbation")["mse"] for path in paths)
    row = contrast.query("subset == 'all' and comparison == 'clamp0' and metric == 'MSE'").iloc[0]
    assert row.esm2_minus_onehot_paired == pytest.approx((b - d).mean())
    completion = study_dir / "complete.json"
    proof = file_sha256(completion)
    study(["test", "--include-budget", *args])
    assert file_sha256(completion) == proof
    sealed = runs / groups["D"][1] / "test/complete.json"
    saved = sealed.read_bytes()
    sealed.unlink()
    with pytest.raises(FileNotFoundError):
        study(["test", "--include-budget", *args])
    assert not sealed.exists()
    sealed.write_bytes(saved)
    raw_path = runs / groups["A"][1] / "test/prediction_raw.npy"
    raw = np.load(raw_path)
    np.save(raw_path, np.roll(raw, 1, axis=0))
    with pytest.raises(ValueError, match="Frozen test samples"):
        study(["test", "--include-budget", *args])


def test_study_forwards_stop_and_waits_before_starting_another_group(monkeypatch):
    command = runpy.run_path(str(ROOT / "scripts/cmp_state_study.py"))["run_stage_command"]
    original = signal.getsignal(signal.SIGTERM)
    received = []

    class Child:
        def send_signal(self, signum):
            received.append(signum)

        def wait(self):
            signal.raise_signal(signal.SIGTERM)
            assert received == [signal.SIGTERM]
            return 0

    monkeypatch.setattr("subprocess.Popen", lambda args, *, start_new_session: Child())
    with pytest.raises(SystemExit) as stopped:
        command(["synthetic-group"])
    assert stopped.value.code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) == original
