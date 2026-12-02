# Replogle–Nadig 复现结果

正式测试：26,878 个扰动细胞、380 个扰动、2,000 HVG；真实对照与预测端对照一致。

| 指标 | 原文 Table 3 | 本次 | 95% 区间 |
| --- | ---: | ---: | ---: |
| PDCorr | 0.437 | 0.44006 | [0.40624, 0.47732] |
| MSE | 0.0079 | 0.0080287 | [0.0074619, 0.0086711] |
| MAE | 0.061 | 0.060679 | [0.059022, 0.062307] |
| PDS_L1 | 0.82 | 0.84798 | [0.82694, 0.86662] |
| PDS_L2 | 0.853 | 0.86825 | [0.84965, 0.88635] |
| PDS_cos | 0.833 | 0.80417 | [0.77635, 0.83085] |
| DEOver | 0.232 | 0.20544 | [0.18065, 0.22926] |
| DEPrec | 0.24 | 0.10606 | [0.092252, 0.12075] |
| DirAgr | 0.766 | 0.84458 | [0.81956, 0.8687] |

区间来自测试扰动的 2,000 次 bootstrap，反映条件间差异，不代表多次独立训练的误差。

检查点与采样设置：

```json
{
  "checkpoint": "/home/dataset-assist-0/whs/ocoo-t/runs/repro6_main/best_denoise.pt",
  "checkpoint_sha256": "af2d125c7e21d958752726280437fd31b98d0b07eff91455d1d3e762c61557e9",
  "step": 34000,
  "weights": "ema_0.9996",
  "split": "test",
  "cap": null,
  "guidance": 1.05,
  "cfg_min": 0.05,
  "cfg_max": 0.9,
  "clamp": true,
  "de": true,
  "seed": 4242,
  "steps": 50,
  "batch_size": 32,
  "noise_std": 0.75,
  "model": {
    "dim": 768,
    "depth": 12,
    "heads": 12,
    "mlp_ratio": 4.0,
    "swiglu_convention": "param_matched",
    "context_tokens": 32,
    "context_start": 3,
    "drop_prob": 0.1,
    "value_hidden": 768,
    "time_dim": 256,
    "time_scale": 100.0,
    "pos_encoding": true,
    "batch_condition": false,
    "cell_init_std": 0.02,
    "batch_init_std": 0.02,
    "grad_checkpoint": false,
    "pert_projection": "separate",
    "value_input_init": "kaiming",
    "position_scale": 0.1,
    "gene_proj_init_scale": 1.0,
    "null_condition_init": "zero",
    "attn_drop": 0.1,
    "proj_drop": 0.15,
    "pert_drop": 0.15,
    "dropout_layer_policy": "jit_middle",
    "condition_dropout_mode": "balanced_3mode",
    "drop_cell_only_prob": 0.08,
    "drop_pert_only_prob": 0.08,
    "drop_both_prob": 0.06
  }
}
```

原文未公开的实现选择与所有尝试见 `paper/implementation_notes.md`；本表由实际 Cell Eval 结果生成，不自动判定复现成功。
