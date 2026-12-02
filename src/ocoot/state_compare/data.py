"""Index STATE cell sets directly into the round-six memory-mapped matrix."""
import hashlib
import json

import numpy as np
import torch

from ocoot.runtime import file_sha256


# Hash array contents for labels, independent of npz compression and JSON layout.
ROUND6_LABELS = "024cae4e1c7c73f4337a838d0291b4684b601154ceaf98276e442747380f530f"
ROUND6_EXPRESSION = "9fdfab26056c7f9b5b024b8206357847aafddfed8b385bfb0d7f349b3cf0596c"
ROUND6_TARGET_ESM = "b11cb1bc8899cb642142bb0ac7abb049248ef2cd1e5e89da8a46e412fcfc461b"


def round6_identity(data, esm_features=None):
    vocab = {key: data.vocab[key] for key in ("all_genes", "genes", "cell_lines")}
    digest = hashlib.sha256(json.dumps(vocab, sort_keys=True, separators=(",", ":")).encode())
    for key in ("pert", "cell", "split", "gene_indices"):
        digest.update(np.asarray(data.meta[key], dtype="<i8").tobytes())
    if digest.hexdigest() != ROUND6_LABELS:
        raise ValueError("Cell assignments, split, target vocabulary or HVG order differ from round six")
    expression_hash = file_sha256(data.path / "expression.npy")
    if expression_hash != ROUND6_EXPRESSION:
        raise ValueError("expression.npy differs from the round-six log1p HVG matrix")
    identity = {"labels_sha256": digest.hexdigest(), "expression_sha256": expression_hash}
    if esm_features is not None:
        targets = target_ids(data, include_control_targets=False)
        # Verify the target-to-protein mapping without depending on roundoff in
        # the mean fallback for missing targets or the torch serialization format.
        observed = ~esm_features[targets, 5120:].bool().any(dim=1)
        prior = hashlib.sha256(observed.numpy().tobytes())
        prior.update(esm_features[targets[observed.numpy()], :5120].numpy().tobytes())
        if prior.hexdigest() != ROUND6_TARGET_ESM:
            raise ValueError("Target ESM2 features or missing identities differ from round six")
        identity["matched_target_esm_sha256"] = prior.hexdigest()
    return identity


def target_ids(data, include_control_targets):
    perts = data.meta["pert"]
    return np.unique(perts if include_control_targets else perts[data.meta["split"] != 3])


def target_features(data, encoding, include_control_targets=False):
    targets = target_ids(data, include_control_targets)
    size = len(data.vocab["all_genes"])
    if encoding == "onehot":
        table = torch.zeros(size, len(targets))
        table[targets, torch.arange(len(targets))] = 1
        return table, 0
    if encoding != "esm2":
        raise ValueError(f"Unknown target encoding {encoding!r}")
    saved = torch.load(data.path / "embeddings.pt", weights_only=True, map_location="cpu")
    esm, missing = saved["embeddings"], saved["missing"]
    if (esm.shape != (size, 5120) or esm.dtype != torch.float32 or
            missing.shape != (size,) or missing.dtype != torch.bool or not torch.isfinite(esm).all()):
        raise ValueError("Invalid round-six ESM2 feature table")
    missing_targets = targets[missing[targets].numpy()]
    indicators = torch.zeros(size, len(missing_targets))
    indicators[missing_targets, torch.arange(len(missing_targets))] = 1
    return torch.cat((esm, indicators), dim=1), len(missing_targets)


def condition_groups(cell, pert, rows):
    """Map (line, target) to the original row numbers, preserving within-group order."""
    ordered = rows[np.lexsort((pert[rows], cell[rows]))]
    boundaries = (np.diff(cell[ordered]) != 0) | (np.diff(pert[ordered]) != 0)
    groups = np.split(ordered, np.flatnonzero(boundaries) + 1)
    return {(int(cell[g[0]]), int(pert[g[0]])): g for g in groups if len(g)}


class CellSets:
    def __init__(self, data, include_control_targets=False):
        self.data = data
        self.include_control_targets = bool(include_control_targets)
        cell, pert = data.meta["cell"], data.meta["pert"]
        self.controls = {int(line): data.control[cell[data.control] == line]
                         for line in np.unique(cell[data.control])}
        train_rows = (np.concatenate((data.train, data.control))
                      if self.include_control_targets else data.train)
        allowed_splits = (0, 3) if self.include_control_targets else (0,)
        if not np.all(np.isin(data.meta["split"][train_rows], allowed_splits)):
            raise ValueError("Training target rows must come strictly from allowed training splits")
        groups = condition_groups(cell, pert, train_rows)
        self.train_groups = list(groups.values())
        self.train_lines = [line for line, target in groups]
        self.train_target_cells = len(train_rows)
        # Equal expected weight per training cell despite widely varying group sizes.
        self.weights = np.array([len(rows) for rows in self.train_groups], dtype=np.float64) / self.train_target_cells
        if set(np.unique(cell)) != set(self.controls):
            raise ValueError("Each cell line requires a non-targeting control pool")

    def training_rows(self, seed, step, n_sets, set_size):
        """A global optimizer step determines the draws, independent of DDP sharding."""
        rng = np.random.default_rng([seed, step])
        choices = rng.choice(len(self.train_groups), size=n_sets, p=self.weights)
        treated = np.empty((n_sets, set_size), dtype=np.int64)
        basal = np.empty_like(treated)
        for i, choice in enumerate(choices):
            rows = self.train_groups[choice]
            pool = self.controls[self.train_lines[choice]]
            treated[i] = rng.choice(rows, set_size, replace=len(rows) < set_size)
            basal[i] = rng.choice(pool, set_size, replace=len(pool) < set_size)
        return treated, basal

    def inputs(self, basal_rows, pert_ids, features):
        # This interface accepts expression row numbers only for control cells.
        if not np.all(self.data.meta["split"][basal_rows] == 3):
            raise ValueError("Basal expression must come from non-targeting controls")
        device = features.device
        return {
            "ctrl_cell_emb": torch.from_numpy(self.data.x[basal_rows]).to(device),
            "pert_emb": features[torch.as_tensor(pert_ids, device=device)],
        }
