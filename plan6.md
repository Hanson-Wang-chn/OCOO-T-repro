# OCOO-T Replogle–Nadig 第六轮复现执行手册（`plan6.md`）

> 分支：`codex/repro6`（基于归档后的 `codex/repro5` 干净分出）。
> 代码与配置已全部修改并完成回归测试与 4×A100 实机验证；监督智能体**无需再改代码或补跑小实验**，直接按本手册执行全量重训、验证校准、单次冻结测试并全程在线监看即可。

---

## 一、本轮改动与已验证状态

所有改动严格忠于 OCOO-T v2 原论文核心算法（Rectified Flow `v-prediction`、`logit-normal(-0.8, 0.8)`、Eq. 11 双条件 CFG、AdamW `β=(0.9,0.95)` 零 weight decay、`effective_batch=512`、`lr=1e-4`、5 轮 warmup + cosine 至 0、双 EMA 默认 `0.9996`、50 步 Heun + 末步 Euler、2,000 HVG 不做 patch），针对第五轮暴露的五大根因完成代码与配置修复：

1. **补齐 JiT `SwiGLU` 的 `ffn_dropout`（[src/ocoot/model.py](src/ocoot/model.py)）**：对齐 `paper/jit_models.py`（`w3(ffn_dropout(hidden))`），在 `jit_middle`（第 3–8 层）启用 `attn_drop: 0.1`、`proj_drop: 0.15`，配合 `epochs: 80`、`min_epochs: 45`、`early_stop_patience_epochs: 20`，抑制 E32 后过拟合并保证充分 cosine 退火。
2. **解耦扰动投影与 ESM2 输入训练期 Dropout**：启用 `pert_projection: separate`（对齐 Fig. 1 独立 `Perturbation encoder`）+ `pert_drop: 0.15`（仅训练期作用于 5,120 维 ESM2 输入，推理时严格等价线性投影），修复 2000:1 基因 token 梯度挤压与 8 个全局未见扰动崩盘。
3. **修复 `time_scale` 与条件累加精度**：`time_scale: 100.0`（激活 62.9% 正弦维度、50 步网格零混叠，避免 `||t_emb||` 暴涨）+ `cond` / `context` 条件向量在 `float32` 下累加，消除 BF16 下压制 `p`/`c` 精度及高 `t` 区间退化。
4. **修复连续值 MLP 初始化**：`value_input_init: kaiming`（PyTorch `nn.Linear(1, 768)` 标准默认 `weight, bias ~ U(-1, 1)`），恢复 `z = 0` 附近非线性分辨力，收窄近零模糊带与 `clamp0` DEPrec 差距。
5. **均衡三模式条件 Dropout 与内部窗 CFG 校准**：启用 `condition_dropout_mode: balanced_3mode`（`0.08 / 0.08 / 0.06`，将 `v_uncond` 训练覆盖从 1% 提至 6%）；周期验证改用 `w=1.05, [0.05, 0.90]`；`configs/repro6_postprocess.json` 登记 6 档尺度 `[0.75, 0.9, 1.05, 1.15, 1.25, 1.375]`、4 个窗口 `[0.05, 0.85]`、`[0.05, 0.90]`、`[0.10, 0.90]`、`[0.0, 1.0]`、`screen_cap: 24`、`refine_top: 4`、`mse_weight: 10.0`；并补齐 `final_ema.pt` 的 `weights: ema_0.9996` 元数据。
6. **已完成的前置验证**：
   - 单元测试：`pytest -q` **123 项全通过**；
   - 4×A100 实机核验：参数量 **`140,808,961`**，4 卡 vs 单卡同批梯度相对 L2 偏差 **`5.64e-9`**，全随机配置跨 rank 校验和差 **`0.000e+00`**，实测稳态吞吐 **`266.05 cells/s`**（约 36 分钟/轮），单卡峰值显存 **`18.69 GB / 40 GB`**；训练、断点保存、`probe_velocity.py` 及 4 卡 `evaluate.py` 均已实机跑通。

---

## 二、标准执行命令

先确保处于仓库根目录 `/home/dataset-assist-0/whs/ocoo-t`、分支 `codex/repro6`，使用独立环境 `/home/whs/miniconda3/envs/ocoo-t`：

```bash
export PATH=/home/whs/miniconda3/envs/ocoo-t/bin:$PATH
git branch --show-current   # 应为 codex/repro6
nvidia-smi                  # 确认 4 张 A100 空闲
```

### Step 1：启动 4 卡全量重训（预计 ~45–52 小时，65–80 轮）

支持断点幂等续训；若中途中断，**直接重跑同一命令**即可从 `last.pt` 无缝接续（切勿加 `--fresh`）：

```bash
python -m torch.distributed.run --standalone --nproc-per-node=4 \
  scripts/train.py --config configs/repro6_main.yaml
```

> 提示：推荐先跑 Step 1，完成后按 Step 2 核对 `best_generation.pt` / `best_denoise.pt` / `final_ema.pt`，再跑 Step 3。

### Step 2：训练结束后验证轮次复核与过拟合探针（仅验证集，约 15 分钟）

1. 检查 `best_generation.pt`、`best_denoise.pt` 与 `final_ema.pt` 所在步数，并运行速度探针：

```bash
python - <<'PY'
import torch
for name in ("best_generation.pt", "best_denoise.pt", "final_ema.pt"):
    s = torch.load(f"runs/repro6_main/{name}", map_location="cpu", weights_only=False)
    print(name, "step=", s["step"], "epoch=", round(s["step"] / 1118, 2), "weights=", s.get("weights"))
PY

python scripts/probe_velocity.py \
  --checkpoint runs/repro6_main/best_generation.pt \
  --outdir runs/repro6_main/velocity_probe/best_generation
```

2. 若 `best_denoise.pt` 或 `final_ema.pt` 与 `best_generation.pt` 相差 **≥ 5 轮（≥ 5,590 步）**，在验证集 `cap=24` 上用同一套温和 CFG 快速配对比较（绝不碰测试集）：

```bash
for NAME in best_generation best_denoise final_ema; do
  python -m torch.distributed.run --standalone --nproc-per-node=4 \
    scripts/evaluate.py \
    --checkpoint "runs/repro6_main/${NAME}.pt" \
    --split validation --cap 24 --batch-size 32 \
    --guidance 1.05 --cfg-min 0.05 --cfg-max 0.9 --clamp \
    --outdir "runs/repro6_main/val_ckpt_compare/${NAME}"
done
```

按验证集 `S = PDCorr + (PDS_L1 + PDS_L2 + PDS_cos)/3 - 10 * MSE` 选出更优的 EMA 检查点作为 `SELECTED_CKPT`（默认 `runs/repro6_main/best_generation.pt`）。

### Step 3：验证集 CFG 校准 → 后处理选型 → 质量门控 → 单次冻结测试 → 报告（预计 ~8 小时）

`runs/repro6_main/finished.json` 存在时，本命令自动跳过训练，依次完成：24 组 `cap=24` 多窗筛选 + 4 组 4,825 细胞全量精炼（~5h）→ CPU `floor=0.0/0.05` 统一 `S` 选型与全部 8 项质量检查 → 单次冻结全量测试 26,878 细胞（~2.9h）→ 生成 `results/REPORT.md` 与 `results_clamp0/REPORT.md`：

```bash
SELECTED_CKPT=runs/repro6_main/best_generation.pt   # 若 Step 2 中其他 EMA 检查点更优则改用之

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

---

## 三、在线监督监测标准与应急处置

### 3.1 常规巡检命令（每 20–30 分钟查看一次，勿忙等 `sleep`）

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
cat runs/repro6_main/checkpoint_state.json
tail -n 8 runs/repro6_main/events.jsonl
```

启动后前 15 分钟确认：4 卡利用率 ~95–100%、单卡显存 ~18–22 GB、吞吐 ~255–275 cells/s、`loss` 与 `grad_norm` 有限且平稳下降。

### 3.2 健康里程碑参考（锚定第五轮 `repro5_main` 实测曲线）

| 轮次（步数） | 第五轮历史参考（`ema_emse` / `PDCorr` / `PDS_L2` / `PDS_cos` / `MSE`） | 第六轮预期健康表现 |
| --- | --- | --- |
| **E5** (5,590) | `0.1247` / `0.283` / `0.584` / `0.527` / `0.0275` | `ema_emse < 0.130`，`MSE < 0.030`（EMA 滞后属正常） |
| **E10** (11,180) | `0.1031` / `0.356` / `0.732` / `0.619` / `0.0190` | `ema_emse ≤ 0.103`，`ema_to_raw_gap < 3%`，`PDCorr ≥ 0.34` |
| **E15** (16,770) | `0.0992` / `0.375` / `0.791` / `0.754` / `0.0108` | `ema_emse` 反超 `raw_emse`，`MSE ≤ 0.0110` |
| **E35** (39,130) | `0.0987`（见底）/ `0.392` / `0.846` / `0.805` / `0.0116` | `ema_emse ≤ 0.0985`，`MSE ≤ 0.0105`，`PDS_cos ≥ 0.80` 且尚未见顶 |
| **E45–80** | 第五轮 E40 起过拟合恶化（E50 `MSE=0.0142`） | 在 `SwiGLU` + `pert_drop` 保护下平滑收敛至 E60–80，`PDS_cos` 继续爬升且 `MSE` 保持低位 |

### 3.3 简明异常处置规则

1. **进程意外退出或卡死**：确认无残留训练进程后，直接重跑 Step 1 同一命令从 `last.pt` 幂等续训。
2. **触发 EMA 健康熔断（`event: "ema_health_stop"`，`step ≥ 12000` 时 `ema_to_raw_gap > 4%`）**：**立即停止，切勿调大阈值硬跑**；检查 `snapshots/before_ema_health_stop_*.pt` 并核查 4 卡梯度一致性后再汇报用户。
3. **周期早停疑似误触发**：若 `finished.json` 显示 `stopped_early: true`，但 `events.jsonl` 中 `ema_endpoint_mse` 与每 10 轮 `validation_unguided`（`w=None`）仍在持续改善，可用以下命令跑满 80 轮 cosine 预算：
   ```bash
   python -m torch.distributed.run --standalone --nproc-per-node=4 \
     scripts/train.py --config configs/repro6_main.yaml --finish-schedule
   ```
4. **校准最优 `w` 落到网格边界（`0.75` 或 `1.375`）**：在测试前仅用验证集补测更外侧两档（如 `0.60,0.675` 或 `1.50`）确认峰值，严禁凭测试集调参。
5. **完整验证未通过全部质量门槛（`run_experiment.py` 返回退出码 `2` 并停在测试前）**：**严禁擅自绕过门控或运行测试**；整理 `runs/repro6_main/calibration/postprocessing/review.json` 全部候选指标及差距原因向用户汇报。

---

## 四、完成验收

- 核对 `runs/repro6_main/results/REPORT.md`（验证选定后处理）与 `runs/repro6_main/results_clamp0/REPORT.md`（同批原始样本 `clamp0` 对照），对照论文 Table 3 与 `repro5.md` 全部 9 项指标，并单独核查 8 个全局未见扰动与 `clamp0` 的 `DEPrec` 改善情况；
- 产出归档 `repro6.md`，确认全部 GPU 已释放（`nvidia-smi` 为 `0 MiB / 0%`），在 `codex/repro6` 提交结果元数据。
