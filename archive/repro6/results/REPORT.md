# Replogle–Nadig 复现结果

正式测试：26,878 个扰动细胞、380 个扰动、2,000 HVG；真实对照与预测端对照一致。

本次采用完整验证锁定的近零阈值 **0.05**：将低于该值的生成表达置0。原文未公开这一处理细节，属于明确记录的复现选择。下面同时保留相同raw样本的原始clamp0对照；未根据测试结果选择阈值。

| 指标 | 原文 Table 3 | 本次 | 95% 区间 |
| --- | ---: | ---: | ---: |
| PDCorr | 0.437 | 0.43833 | [0.40446, 0.47566] |
| MSE | 0.0079 | 0.00808 | [0.0075041, 0.0087254] |
| MAE | 0.061 | 0.060881 | [0.059208, 0.062526] |
| PDS_L1 | 0.82 | 0.84846 | [0.8273, 0.8672] |
| PDS_L2 | 0.853 | 0.86841 | [0.85006, 0.88663] |
| PDS_cos | 0.833 | 0.8037 | [0.77541, 0.82997] |
| DEOver | 0.232 | 0.2739 | [0.24514, 0.30395] |
| DEPrec | 0.24 | 0.25743 | [0.23156, 0.28364] |
| DirAgr | 0.766 | 0.8426 | [0.81653, 0.86664] |

同一生成样本的后处理对照：

| 指标 | 原始clamp0 | 验证选定处理 |
| --- | ---: | ---: |
| PDCorr | 0.44006 | 0.43833 |
| MSE | 0.0080287 | 0.00808 |
| MAE | 0.060679 | 0.060881 |
| PDS_L1 | 0.84798 | 0.84846 |
| PDS_L2 | 0.86825 | 0.86841 |
| PDS_cos | 0.80417 | 0.8037 |
| DEOver | 0.20544 | 0.2739 |
| DEPrec | 0.10606 | 0.25743 |
| DirAgr | 0.84458 | 0.8426 |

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
  "de": true,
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
  },
  "noise_std": 0.75,
  "batch_size": 32,
  "steps": 50,
  "guidance": 1.05,
  "cfg_min": 0.05,
  "cfg_max": 0.9,
  "clamp": true,
  "seed": 4242,
  "zero_floor": 0.05,
  "baseline_evaluation_dir": "/home/dataset-assist-0/whs/ocoo-t/runs/repro6_main/test_full_clamp0",
  "postprocess_selection_sha256": "4b3749d2f11f71b05324d328c7d0bf8c37fc4c95e572646f8762d14d75444c94"
}
```

原文未公开的实现选择与所有尝试见 `paper/implementation_notes.md`；本表由实际 Cell Eval 结果生成，不自动判定复现成功。
