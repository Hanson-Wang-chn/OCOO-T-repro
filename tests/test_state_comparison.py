import json

import numpy as np
import pandas as pd
import pytest
import torch

from ocoot.data import BenchmarkData
from ocoot.distributed import TrainingRanks
from ocoot.evaluate import METRICS
from ocoot.postprocess import DEFAULT_THRESHOLDS
from ocoot.state_compare.data import CellSets, round6_identity, target_features
from ocoot.state_compare.evaluation import paired_comparison, predict
from ocoot.state_compare.model import StateConfig, build_state
from ocoot.state_compare.protocol import evaluate_stage, floor_selection
from ocoot.state_compare.training import train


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
        n = 65 + pert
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


PLAN = {"floors": [0.0, 0.05], "quality_thresholds": DEFAULT_THRESHOLDS,
        "calibration": {"seed": 4242, "mse_weight": 10.0, "screen_cap": 24}}
TINY = StateConfig("onehot", 42, 8, 4, 16, 32, 1, 2, 8, 0.001, 10, 2, 1, 1)


def test_sampling_uses_only_train_targets_and_matched_controls(panel):
    sets = CellSets(panel)
    treated, basal = sets.training_rows(42, 10, 32, 64)
    np.testing.assert_array_equal(treated, sets.training_rows(42, 10, 32, 64)[0])
    assert np.all(panel.meta["split"][treated] == 0)
    assert np.all(panel.meta["split"][basal] == 3)
    np.testing.assert_array_equal(panel.meta["cell"][treated], panel.meta["cell"][basal])
    for field in ("cell", "pert"):
        values = panel.meta[field][treated]
        assert np.all(values == values[:, :1])
    assert not np.array_equal(treated, sets.training_rows(42, 11, 32, 64)[0])
    with pytest.raises(ValueError, match="split"):
        round6_identity(panel)


def test_both_target_encodings_preserve_unseen_and_missing_identities(panel):
    onehot, extra = target_features(panel, "onehot")
    assert extra == 0
    torch.testing.assert_close(onehot[:7], torch.eye(7))
    esm = torch.ones(len(panel.vocab["all_genes"]), 5120)
    missing = torch.zeros(len(esm), dtype=torch.bool)
    missing[[0, 1, 7]] = True
    torch.save({"embeddings": esm, "missing": missing}, panel.path / "embeddings.pt")
    features, extra = target_features(panel, "esm2")
    assert extra == 2  # The control has no target encoding.
    torch.testing.assert_close(features[:, :5120], esm)
    torch.testing.assert_close(features[:2, -2:], torch.eye(2))
    assert features[2:, -2:].count_nonzero() == 0


def test_prediction_keeps_row_order_and_cannot_read_heldout_expression(panel):
    features, _ = target_features(panel, "onehot")

    class Probe(torch.nn.Module):
        cell_sentence_len = 16

        def forward(self, batch, padded):
            assert set(batch) == {"ctrl_cell_emb", "pert_emb"}
            targets = batch["pert_emb"].argmax(-1)
            assert targets.unique().numel() == 1 and not padded
            assert len(targets) <= self.cell_sentence_len
            return batch["ctrl_cell_emb"] + targets[:, None]

    model = Probe()
    sets = CellSets(panel)
    panel.x = np.array(panel.x)
    panel.x[panel.test] = np.nan
    indices = panel.test[::-1]
    prediction, basal = predict(model, sets, features, indices, 4242)
    expected = panel.x[basal] + panel.meta["pert"][indices, None].astype(np.float32)
    np.testing.assert_array_equal(prediction, expected)
    np.testing.assert_array_equal(basal, predict(model, sets, features, indices, 4242)[1])
    assert np.all(panel.meta["split"][basal] == 3)


def test_floor_policy_keeps_weak_baselines_and_prefers_feasible_candidates():
    weak = dict.fromkeys(METRICS.values(), 0.0)
    weak["PDCorr"] = 0.8
    strong = dict.fromkeys(METRICS.values(), 1.0)
    strong.update(PDCorr=0.4, MSE=0.01, MAE=0.06)
    assert floor_selection({0: weak, .05: weak}, PLAN)["zero_floor"] == 0
    assert floor_selection({0: {**strong, "DEPrec": 0, "PDCorr": 1}, .05: strong},
                           PLAN)["zero_floor"] == .05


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
    ranks = TrainingRanks()
    sets = CellSets(panel)
    features, _ = target_features(panel, "onehot")

    def new_model():
        torch.manual_seed(TINY.seed)
        return build_state(TINY, len(panel.vocab["genes"]), features.shape[1], 0)

    # Interrupt after a real optimizer checkpoint. Replaying the remainder must
    # give the same parameters and best checkpoint step as an uninterrupted fit.
    run = tmp_path / "resume"
    run.mkdir()
    original_draw = sets.training_rows

    def interrupt(seed, step, n_sets, set_size):
        if step == 2:
            raise InterruptedError
        return original_draw(seed, step, n_sets, set_size)

    with monkeypatch.context() as patch:
        patch.setattr(sets, "training_rows", interrupt)
        with pytest.raises(InterruptedError):
            train(TINY, new_model(), sets, features, run, "fixture", ranks, PLAN["calibration"])
    resumed = new_model()
    train(TINY, resumed, sets, features, run, "fixture", ranks, PLAN["calibration"])
    reference_run = tmp_path / "uninterrupted"
    reference_run.mkdir()
    reference_model = new_model()
    train(TINY, reference_model, sets, features, reference_run, "fixture", ranks, PLAN["calibration"])
    for key, value in resumed.state_dict().items():
        torch.testing.assert_close(value, reference_model.state_dict()[key], atol=0, rtol=0)
    best = json.loads((run / "training_complete.json").read_text())["best"]
    assert best["step"] == json.loads((reference_run / "training_complete.json").read_text())["best"]["step"]

    archive = tmp_path / "reference"
    with pytest.raises(ValueError, match="freeze"):
        evaluate_stage("test", resumed, sets, features, run, "fixture", PLAN, archive)
    selection = evaluate_stage("freeze", resumed, sets, features, run, "fixture", PLAN, archive)
    assert len(selection["candidates"]) == 2
    assert all(set(c["metrics"]) == set(METRICS.values()) for c in selection["candidates"])
    targets = np.array(panel.vocab["all_genes"])[np.unique(panel.meta["pert"][panel.test])]
    # Synthetic reference scores only exercise the paired-report join and its NaN handling.
    baseline = pd.DataFrame(0.3, index=targets, columns=list(METRICS))
    baseline.index.name = "perturbation"
    baseline.loc["T5", "de_direction_match"] = np.nan
    for name in ("test_full_postprocess", "test_full_clamp0"):
        directory = archive / name / "metrics"
        directory.mkdir(parents=True)
        baseline.iloc[::-1].to_csv(directory / "results.csv")

    def interrupt_scoring(*args):
        raise InterruptedError("synthetic DE interruption")

    with monkeypatch.context() as patch:
        patch.setattr("ocoot.state_compare.protocol.score_floor", interrupt_scoring)
        with pytest.raises(InterruptedError, match="synthetic DE interruption"):
            evaluate_stage("test", resumed, sets, features, run, "fixture", PLAN, archive)
    assert (run / "test/samples.json").is_file()
    assert not (run / "test/complete.json").exists()
    with monkeypatch.context() as patch:
        patch.setattr("ocoot.state_compare.protocol.save_predictions",
                      lambda *args: pytest.fail("Regenerated frozen test samples"))
        result = evaluate_stage("test", resumed, sets, features, run, "fixture", PLAN, archive)
    assert set(result["metrics"]["selected"]) == set(METRICS.values())
    np.testing.assert_array_equal(np.load(run / "test/indices.npy"), panel.test)
    counts = json.loads((run / "test/floor_0/population_counts.json").read_text())
    assert counts == {"generated_cells": len(panel.test), "real_perturbed_cells": len(panel.test),
                      "shared_real_controls": len(sets.controls[0])}
    table = pd.read_csv(run / "test/comparison.csv")
    assert len(table) == 2 * 3 * 9
    unseen = table.query("subset == 'globally_unseen' and metric == 'DirAgr'")
    assert (unseen.n_targets == 2).all() and (unseen.n_paired <= 1).all()
    assert evaluate_stage("test", resumed, sets, features, run, "fixture", PLAN, archive) == result
    path = run / "validation/selection.json"
    path.write_text(json.dumps({**selection, "step": 123}))
    with pytest.raises(ValueError, match="changed"):
        evaluate_stage("test", resumed, sets, features, run, "fixture", PLAN, archive)
