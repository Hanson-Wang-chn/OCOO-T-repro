"""Build an untrained upstream State Transition model for log1p HVGs."""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class StateConfig:
    perturbation_features: str
    seed: int
    set_size: int
    sets_per_step: int
    hidden_dim: int
    intermediate_dim: int
    layers: int
    heads: int
    head_dim: int
    learning_rate: float
    gradient_clip: float
    max_steps: int
    validate_every: int
    save_every: int

    def __post_init__(self):
        if self.perturbation_features not in {"esm2", "onehot"}:
            raise ValueError("perturbation_features must be esm2 or onehot")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        for key in ("set_size", "sets_per_step", "hidden_dim", "intermediate_dim", "layers",
                    "heads", "head_dim", "max_steps", "validate_every", "save_every"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for value in (self.learning_rate, self.gradient_clip):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("learning_rate and gradient_clip must be positive and finite")


def build_state(config, n_genes, feature_dim, missing_id_columns):
    from state.tx.models.state_transition import StateTransitionPerturbationModel

    model = StateTransitionPerturbationModel(
        input_dim=n_genes, output_dim=n_genes, gene_dim=n_genes, hvg_dim=n_genes,
        pert_dim=feature_dim, hidden_dim=config.hidden_dim, cell_set_len=config.set_size,
        n_encoder_layers=1, n_decoder_layers=1, predict_residual=True,
        embed_key="X_hvg", output_space="gene", gene_decoder_bool=False,
        loss="energy", distributional_loss="energy", mmd_num_chunks=1,
        batch_encoder=False, use_batch_token=False, lr=config.learning_rate,
        transformer_backbone_key="llama",
        transformer_backbone_kwargs={
            "bidirectional_attention": True, "use_rotary_embeddings": False,
            "use_cache": False, "attention_dropout": 0.0,
            "hidden_size": config.hidden_dim, "intermediate_size": config.intermediate_dim,
            "num_hidden_layers": config.layers, "num_attention_heads": config.heads,
            "num_key_value_heads": config.heads, "head_dim": config.head_dim,
            "max_position_embeddings": config.set_size,
        },
    )
    # A separate indicator for each missing target preserves its identity, as in
    # round six. Its contribution starts at zero alongside the frozen mean ESM2.
    if missing_id_columns:
        with torch.no_grad():
            model.pert_encoder[0].weight[:, -missing_id_columns:].zero_()
    return model
