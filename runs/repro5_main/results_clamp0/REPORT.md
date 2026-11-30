# Replogle–Nadig 复现结果

正式测试：26,878 个扰动细胞、380 个扰动、2,000 HVG；真实对照与预测端对照一致。

| 指标 | 原文 Table 3 | 本次 | 95% 区间 |
| --- | ---: | ---: | ---: |
| PDCorr | 0.437 | 0.42936 | [0.39608, 0.46552] |
| MSE | 0.0079 | 0.0085719 | [0.0079294, 0.0092768] |
| MAE | 0.061 | 0.062514 | [0.060805, 0.064266] |
| PDS_L1 | 0.82 | 0.8388 | [0.81726, 0.85739] |
| PDS_L2 | 0.853 | 0.85868 | [0.83931, 0.87757] |
| PDS_cos | 0.833 | 0.7992 | [0.77142, 0.8254] |
| DEOver | 0.232 | 0.19996 | [0.17573, 0.22451] |
| DEPrec | 0.24 | 0.10718 | [0.093254, 0.12192] |
| DirAgr | 0.766 | 0.85124 | [0.82823, 0.87254] |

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
  "guidance": 1.05,
  "cfg_min": 0.0,
  "cfg_max": 1.0,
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
  }
}
```

原文未公开的实现选择与所有尝试见 `paper/implementation_notes.md`；本表由实际 Cell Eval 结果生成，不自动判定复现成功。
