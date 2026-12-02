"""Build an untrained upstream State Transition model for log1p HVGs."""
from contextlib import redirect_stdout
from dataclasses import dataclass
import hashlib
import io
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
    include_control_targets: bool = True
    lr_schedule: str = "constant"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.0
    precision: str = "fp32"
    pad_short_eval_sets: bool = True
    eval_max_value: float | None = 14.0
    experiment_name: str | None = None

    def __post_init__(self):
        if self.experiment_name is not None and (
                not isinstance(self.experiment_name, str) or not self.experiment_name.strip()):
            raise ValueError("experiment_name must be a nonempty string")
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
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("learning_rate and gradient_clip must be positive and finite")
        if not isinstance(self.include_control_targets, bool):
            raise ValueError("include_control_targets must be boolean")
        if self.lr_schedule not in {"constant", "cosine"}:
            raise ValueError("lr_schedule must be constant or cosine")
        if type(self.warmup_steps) is not int or not 0 <= self.warmup_steps <= self.max_steps:
            raise ValueError("warmup_steps must be an integer in [0, max_steps]")
        if (isinstance(self.min_lr_ratio, bool) or not isinstance(self.min_lr_ratio, (int, float))
                or not math.isfinite(self.min_lr_ratio) or not 0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError("min_lr_ratio must be finite and in [0, 1]")
        if self.precision not in {"fp32", "bf16-mixed"}:
            raise ValueError("precision must be fp32 or bf16-mixed")
        if not isinstance(self.pad_short_eval_sets, bool):
            raise ValueError("pad_short_eval_sets must be boolean")
        if self.eval_max_value is not None:
            if (isinstance(self.eval_max_value, bool) or not isinstance(self.eval_max_value, (int, float))
                    or not math.isfinite(self.eval_max_value) or not 0.0 < self.eval_max_value < 15.0):
                raise ValueError("eval_max_value must be None or a finite number in (0, 15)")


def learning_rate_at_step(config: StateConfig, step: int) -> float:
    """Compute the optimizer learning rate for a 1-based global step."""
    if step < 1 or step > config.max_steps:
        raise ValueError(f"step must lie in [1, {config.max_steps}], got {step}")
    if config.warmup_steps > 0 and step <= config.warmup_steps:
        return float(config.learning_rate * (step / config.warmup_steps))
    if config.lr_schedule == "constant":
        return float(config.learning_rate)
    progress = (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    scale = config.min_lr_ratio + (1.0 - config.min_lr_ratio) * cosine
    return float(config.learning_rate * scale)


def _new_state(config, n_genes, feature_dim):
    from state.tx.models.state_transition import StateTransitionPerturbationModel

    # Suppress upstream StateTransitionPerturbationModel.__init__'s unconditional print(self),
    # which would otherwise pollute CLI JSON output and spam every DDP rank.
    with redirect_stdout(io.StringIO()):
        return StateTransitionPerturbationModel(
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


def build_state(config, n_genes, feature_dim, missing_id_columns, *, onehot_dim=None):
    # Arc builds the perturbation projection first. Different input widths would
    # otherwise consume different amounts of RNG before initializing the backbone.
    reference = None
    if onehot_dim is not None and onehot_dim != feature_dim:
        with torch.random.fork_rng(devices=[]):
            reference = _new_state(config, n_genes, onehot_dim).state_dict()
    model = _new_state(config, n_genes, feature_dim)
    if reference is not None:
        del reference["pert_encoder.0.weight"]
        incompatible = model.load_state_dict(reference, strict=False)
        if incompatible.missing_keys != ["pert_encoder.0.weight"] or incompatible.unexpected_keys:
            raise ValueError("Unexpected STATE parameters while matching the shared initialization")
    # A separate indicator for each missing target (and non-targeting when control
    # targets are included) preserves its identity, starting at zero alongside
    # the frozen mean ESM2 fallback.
    if missing_id_columns:
        with torch.no_grad():
            model.pert_encoder[0].weight[:, -missing_id_columns:].zero_()
    return model


def initialization_record(model):
    """Fingerprint the common trainable CPU tensors before the first optimizer step."""
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and name != "pert_encoder.0.weight":
            digest.update(name.encode() + b"\0")
            digest.update(parameter.detach().contiguous().numpy().tobytes())
    return {"trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "shared_initialization_sha256": digest.hexdigest()}
