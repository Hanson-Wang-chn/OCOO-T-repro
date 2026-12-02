# OCOO-T 第六轮复现

本仓库独立复现 OCOO-T v2 在 Replogle–Nadig 单细胞遗传扰动基准上的短面板实验（论文表 3）。模型以扰动和细胞系为条件，使用 Rectified Flow 生成 2,000 个固定高变基因的表达谱。仓库包含数据校验与预处理、单机多卡训练、验证集选型、冻结测试及报告生成。 [论文表 3](https://arxiv.org/html/2606.12838v2#S4.T3) · [实现说明与数据来源](paper/implementation_notes.md)

## 环境与数据

在仓库根目录执行以下命令。记录的运行环境为 Linux、Python 3.11、PyTorch 2.8.0 + CUDA 12.8 和四张 A100 40 GB。请准备支持 CUDA 12.8 的 NVIDIA 驱动及供 `torch.compile` 使用的 C/C++ 编译工具链。完整运行建议预留约 60 GB 磁盘空间，用于下载、解压、预处理、检查点及评估缓存。

```bash
conda env create -f environment.yml
conda activate ocoo-t
nvidia-smi

python scripts/download_data.py
python scripts/prepare_data.py
```

`environment.yml` 安装仓库代码及随附的 Cell Eval 0.8.2。需要按记录版本安装依赖时，可在 Python 3.11 环境中从仓库根目录执行 `python -m pip install -r environment.lock.txt`。

下载脚本按 [SHA256 清单](data/raw/manifest.json) 校验公开 H5AD、固定基因列表和 ESM2 权重，并从仓库内的压缩快照还原 HGNC 表。预处理保留公开数据的 log1p 表达值和基因顺序，按 [PerturbDiff 划分](paper/perturbdiff_reference/configs/data/perturb_data/replogle.yaml) 留出 HepG2 的细胞系与扰动组合。

| 划分 | 细胞数 | 扰动标签数 |
| --- | ---: | ---: |
| 训练 | 572,545 | 2,013 |
| 验证 | 4,825 | 60 |
| 测试 | 26,878 | 380 |
| 非靶向对照 | 39,165 | 1 |

训练读取 `data/processed/` 中的 `expression.npy`、`metadata.npz`、`embeddings.pt` 和 `vocab.json`。如果已有同版本的完整预处理缓存，可直接使用，并在训练配置中设置 `data_dir`。

## 运行第六轮

### 1. 全量训练

```bash
python -m torch.distributed.run --standalone --nproc-per-node=4 \
  scripts/train.py --config configs/repro6_main.yaml
```

默认写入 `runs/repro6_main/`。同一配置重跑时自动从 `last.pt` 恢复模型、优化器、双 EMA 和随机数状态。新实验可复制 YAML 并指定新的 `run_dir`，后续各步骤同步使用新路径。已归档的训练用时约 38.7 小时，在第 55 个 epoch（61,490 步）早停。

### 2. 在验证集上比较 EMA 检查点

第六轮对三个检查点使用同一配对验证设置，以 `PDCorr + mean(PDS_L1, PDS_L2, PDS_cos) - 10 * MSE` 排序。已归档运行选中了 `best_denoise.pt`（34,000 步，EMA 0.9996）。

```bash
for name in best_generation best_denoise final_ema; do
  python -m torch.distributed.run --standalone --nproc-per-node=4 \
    scripts/evaluate.py \
    --checkpoint "runs/repro6_main/${name}.pt" \
    --split validation --cap 24 --batch-size 32 \
    --guidance 1.05 --cfg-min 0.05 --cfg-max 0.9 --clamp \
    --outdir "runs/repro6_main/val_ckpt_compare/${name}"
done
```

各目录的 `metrics/summary.json` 包含评分所需指标。 `--cap 24` 限制每个扰动的生成细胞数，真实参考使用该扰动的全部验证细胞。重新训练后，按本次验证结果选择检查点。

### 3. 校准、冻结测试与生成报告

将 `SELECTED_CKPT` 设置为上一步选定的检查点。以下示例使用已归档运行选中的文件名。

```bash
SELECTED_CKPT=runs/repro6_main/best_denoise.pt

python scripts/run_experiment.py \
  --config configs/repro6_main.yaml \
  --postprocess-plan configs/repro6_postprocess.json \
  --gpu-workers 4 \
  --calibration-checkpoint "$SELECTED_CKPT" \
  --calibration-scales 0.75,0.9,1.05,1.15,1.25,1.375 \
  --calibration-windows 0.05:0.85,0.05:0.9,0.1:0.9,0.0:1.0 \
  --calibration-screen-cap 24 \
  --calibration-refine-top 4 \
  --calibration-mse-weight 10.0
```

总控读取 `finished.json` 后进入验证校准。它筛选 24 组双 CFG 参数，并计算一组普通条件分支作为诊断，为 4 组候选生成完整验证集。随后比较表达阈值 0 与 0.05，按验证评分挑选通过全部检查的候选。若无候选通过全部检查，流程以退出码 2 停在测试前，详情见 `calibration/postprocessing/review.json`。

测试使用冻结的检查点、CFG 与表达阈值，全量生成一次。选定阈值与 `clamp0` 对照共用原始生成样本及 4,976 个真实 HepG2 对照细胞。成功后生成 `results/REPORT.md` 与 `results_clamp0/REPORT.md`。流程中断后可用同一命令续跑。更换检查点或校准设置时，使用新的运行目录以隔离缓存和产物。

## 参数与配置

| 配置项 | 第六轮设置 |
| --- | --- |
| `seed`、`data_dir`、`run_dir` | 42、`data/processed`、`runs/repro6_main` |
| `model.dim`、`depth`、`heads` | 768、12 层、12 头。模型从第 4 层起加入 32 个条件 token |
| `model.pert_projection`、`pert_drop` | 独立扰动投影。训练期 ESM2 扰动输入 dropout 为 0.15 |
| `model.attn_drop`、`proj_drop` | 0.10、0.15，应用于第 4–9 层。后者也用于 SwiGLU 隐层 |
| `model.time_scale`、`value_input_init` | 100、`kaiming`。条件向量以 FP32 相加，关闭 batch 条件 |
| `model.condition_dropout_mode` | `balanced_3mode`。只丢细胞条件、只丢扰动条件、两者均丢的概率分别为 0.08、0.08、0.06 |
| `training.effective_batch`、`micro_batch` | 全局 512、每卡 16。四卡时每卡每步累积 8 个微批次 |
| `training.lr`、`betas`、`weight_decay` | AdamW，学习率 1e-4、β=(0.9, 0.95)、权重衰减 0。预热 5 轮后余弦退火至 0 |
| `training.noise_std`、`p_mean`、`p_std` | 0.75、−0.8、0.8。时间按 logit-normal 抽样，训练使用 BF16 与速度预测 |
| `training.epochs`、`min_epochs`、`early_stop_patience_epochs` | 上限 80 轮，最早第 45 轮进入可早停阶段。验证评分连续 20 轮未达到 0.002 的改善时早停 |
| `training.ema_decays`、`val_generation_epochs` | 维护 0.9999 和 0.9996 两套 EMA。每 5 轮用 EMA 0.9996 做有引导验证 |
| `sampling.steps`、`guidance`、`cfg_min`、`cfg_max` | 周期验证使用 50 个积分区间（Heun，末步 Euler）、双 CFG 1.05、时间窗 [0.05, 0.90] |

完整训练参数见 [repro6_main.yaml](configs/repro6_main.yaml)。[repro6_postprocess.json](configs/repro6_postprocess.json) 记录校准网格、阈值候选和八项完整验证检查。检查线为 PDCorr ≥ 0.35，三种 PDS 均值 ≥ 0.75、单项均 ≥ 0.70，MSE ≤ 0.02，MAE ≤ 0.09，DEOver 和 DEPrec 均 ≥ 0.18，DirAgr ≥ 0.70。

常用运行选项如下。

- `train.py --local-micro-batch N` 调整每卡微批量，保持配置中的全局批量。应保证 512 可被微批量整除，且至少为每卡分配一个微批次。
- `train.py --resume-from PATH` 在新运行目录中从完整训练断点续跑，其他训练配置须匹配。 `--fresh` 用于显式开始新训练，应使用空运行目录。
- `train.py --finish-schedule` 从早停点继续执行原定的余弦预算，属于延长训练的实验选项。
- `run_experiment.py --gpu-workers N` 设置训练与生成使用的本地 GPU 进程数。独立运行训练或评估时，在 `torch.distributed.run` 上设置 `--nproc-per-node`。

## 运行状态与结果

```bash
python scripts/status.py --run-dir runs/repro6_main
tail -n 8 runs/repro6_main/events.jsonl
python -m pytest -q
```

训练与总控状态见 `checkpoint_state.json` 和 `pipeline_state.json`，阶段说明见各输出目录的 `progress.md`，总控子进程输出见 `pipeline.log`。第六轮的原始结果收录在 [archive/repro6](archive/repro6/README.md)，含冻结测试、同样本 `clamp0` 对照、逐扰动分数和训练核验。归档中的主结果为 PDCorr **0.43833**、DEPrec **0.25743**、MSE **0.00808**。 [九项指标与区间](archive/repro6/results/REPORT.md)

| 目录 | 内容 |
| --- | --- |
| `src/ocoot/` | 数据加载、模型、Rectified Flow、分布式训练和评估 |
| `scripts/` | 数据、训练、校准、冻结测试、报告和运行状态入口 |
| `configs/` | 第六轮训练配置与验证选型计划 |
| `paper/` | 论文 v2、实现说明、Cell Eval 源码和 PerturbDiff 数据划分 |
| `archive/repro6/` | 已完成的第六轮结果及证据 |
| `tests/` | 模型、分布式训练、恢复、校准和测试工作流的回归测试 |

`runs/`、处理后的大数据和模型权重由本地运行生成。
