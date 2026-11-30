# Replogle–Nadig 复现结果

正式测试：26,878 个扰动细胞、380 个扰动、2,000 HVG；真实对照与预测端对照一致。

本次采用完整验证锁定的近零阈值 **0.05**：将低于该值的生成表达置0。原文未公开这一处理细节，属于明确记录的复现选择。下面同时保留相同raw样本的原始clamp0对照；未根据测试结果选择阈值。

| 指标 | 原文 Table 3 | 本次 | 95% 区间 |
| --- | ---: | ---: | ---: |
| PDCorr | 0.437 | 0.42834 | [0.39507, 0.46449] |
| MSE | 0.0079 | 0.0086092 | [0.0079623, 0.0093227] |
| MAE | 0.061 | 0.062716 | [0.060992, 0.064466] |
| PDS_L1 | 0.82 | 0.83925 | [0.81799, 0.85775] |
| PDS_L2 | 0.853 | 0.85867 | [0.8394, 0.8776] |
| PDS_cos | 0.833 | 0.79891 | [0.77142, 0.82523] |
| DEOver | 0.232 | 0.27214 | [0.24374, 0.30271] |
| DEPrec | 0.24 | 0.24516 | [0.22002, 0.27181] |
| DirAgr | 0.766 | 0.85211 | [0.82901, 0.87302] |

同一生成样本的后处理对照：

| 指标 | 原始clamp0 | 验证选定处理 |
| --- | ---: | ---: |
| PDCorr | 0.42936 | 0.42834 |
| MSE | 0.0085719 | 0.0086092 |
| MAE | 0.062514 | 0.062716 |
| PDS_L1 | 0.8388 | 0.83925 |
| PDS_L2 | 0.85868 | 0.85867 |
| PDS_cos | 0.7992 | 0.79891 |
| DEOver | 0.19996 | 0.27214 |
| DEPrec | 0.10718 | 0.24516 |
| DirAgr | 0.85124 | 0.85211 |

区间来自测试扰动的 2,000 次 bootstrap，反映条件间差异，不代表多次独立训练的误差。

检查点与采样设置：

```json
{
  "checkpoint": "/home/dataset-assist-0/whs/ocoo-t/runs/repro5_main/best_generation.pt",
  "checkpoint_sha256": "0215840a576a30b5f401d71d7994c70d442a9b65544c81e463a534aed6fd6439",
  "step": 39130,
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
    "time_scale": 1.0,
    "pos_encoding": true,
    "batch_condition": false,
    "cell_init_std": 0.02,
    "batch_init_std": 0.02,
    "grad_checkpoint": false,
    "pert_projection": "shared",
    "position_scale": 0.1,
    "gene_proj_init_scale": 1.0,
    "null_condition_init": "zero",
    "attn_drop": 0.1,
    "proj_drop": 0.1,
    "dropout_layer_policy": "jit_middle",
    "condition_dropout_mode": "independent"
  },
  "noise_std": 0.75,
  "batch_size": 32,
  "steps": 50,
  "guidance": 1.05,
  "cfg_min": 0.0,
  "cfg_max": 1.0,
  "clamp": true,
  "seed": 4242,
  "zero_floor": 0.05,
  "baseline_evaluation_dir": "/home/dataset-assist-0/whs/ocoo-t/runs/repro5_main/test_full_clamp0",
  "postprocess_selection_sha256": "3d99e6fea93deed865805eaf09222bccbed398319d525b7559793670e2c85be6"
}
```

原文未公开的实现选择与所有尝试见 `paper/implementation_notes.md`；本表由实际 Cell Eval 结果生成，不自动判定复现成功。
