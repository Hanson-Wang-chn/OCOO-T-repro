# STATE 与 OCOO-T 的 Replogle–Nadig 第六轮对照

本实验回答两个问题。其一，在同一 HepG2 留出划分、相同输出与同一评分器下，第六轮无批次条件的 ST-HVG 基线与已冻结的 OCOO-T 相差多少。其二，给 ST 加入第六轮 OCOO-T 使用的 ESM2 扰动先验后，模型对已见及未见靶标的表现怎样变化。所有 STATE 模型从随机权重开始训练。外部接口指定细胞系、扰动靶基因及细胞数，输出原始行序与固定 2,000 个 HVG 顺序的单细胞 log1p 表达。分支 `cmp/state` 基于第六轮归档 `3287b87`。正式 STATE 分数待训练、联合冻结和测试后填写。[第六轮冻结报告](archive/repro6/results/REPORT.md)

## 一、实验设计

| 组别 | 注册名称及配置 | 扰动编码 | 训练目标 | 优化步数 | 学习率 | 可训练参数 | 运行目录（`runs/` 下） |
| --- | --- | --- | --- | ---: | --- | ---: | --- |
| **A，主对照** | [第六轮无批次条件的 ST-HVG 基线](configs/cmp_state.yaml) | one-hot，2,024 维 | 扰动 + 对照 | 100,000 | 恒定 `1e-3` | 34,227,816 | `cmp_state_onehot` |
| **B，ESM2** | [共享第六轮 ESM2 扰动先验的 ST-HVG](configs/cmp_state_esm2.yaml) | ESM2，5,120 + 4 维 | 扰动 + 对照 | 100,000 | 峰值 `1e-4`，预热 + 余弦 | 35,244,616 | `cmp_state_esm2` |
| **D，B 的匹配对照** | [与 ESM2 组同调度的 one-hot ST-HVG](configs/cmp_state_onehot_matched.yaml) | one-hot，2,024 维 | 扰动 + 对照 | 100,000 | 同 B | 34,227,816 | `cmp_state_onehot_matched` |
| **C，可选预算消融** | [第六轮近似扰动细胞预算的 ST-HVG](configs/cmp_state_budget.yaml) | one-hot，2,023 维 | 仅扰动 | 7,687 | 恒定 `1e-3` | 34,227,488 | `cmp_state_budget` |

默认正式组为 **A、B、D**。C 在首次启动时决定是否纳入，纳入后与前三组一起冻结。训练前登记成员、配置、训练进程数、两份 OCOO-T 参考表的哈希和预定的编码对比。测试前锁定所有入组模型的验证选择。[整组入口](scripts/cmp_state_study.py)

- **A 对第六轮 OCOO-T** 是两种完整方法在本地基准上的主比较。A 沿用 Arc HepG2 配方中的 one-hot、64 × 64 批量、100,000 步和恒定 `1e-3`。发布的配置启用 `batch_encoder` 并指定 `gem_group`，本实验关闭批次编码。Arc 的 `cell-load` 按组切分 64 细胞的块并补足短块，本实验按组内细胞数取样。A 的 5,323 个训练条件组中有 1,798 组不足 64 个细胞，两种采样方式给它们的权重不同。[Arc HepG2 配置](https://huggingface.co/arcinstitute/ST-HVG-Replogle/blob/60c3810/fewshot/hepg2/config.yaml) · [Arc 采样器](https://github.com/ArcInstitute/cell-load/blob/v0.10.4/src/cell_load/data_modules/samplers.py#L426) · [本地采样器](src/ocoot/state_compare/data.py)
- **B 减 D** 是预先指定的扰动编码对比，主结果固定双方阈值为 `0`（`clamp0`）。两组共享种子、每步目标与对照抽样、批量、优化器、训练步数、验证频率、检查点与阈值选择规则。学习率在前 2,000 步从 `5e-8` 线性升至 `1e-4`，随后余弦降至 `5e-6`。构造 B 时用同种子的 one-hot 随机初始化对齐所有共有权重与偏置，仅输入投影权重随编码宽度改变。审计会比较两组共有参数的 SHA256。B 多出的 1,016,800 个参数来自这层输入投影。A 与 B 同时改变编码和学习率，A 与 D 则可观察 one-hot 下调度变化的影响。[模型与初始化](src/ocoot/state_compare/model.py)
- **预算**。各组每步抽取 64 组 × 64 个目标细胞。A、B、D 各抽样 409,600,000 次，含对照目标。相当于每个训练目标细胞平均抽取 669.60 次。按 611,710 个训练目标细胞的构成计算，预计每组抽到扰动细胞 383,375,181 次，约为 OCOO-T 第六轮 31,482,880 次的 12.18 倍。C 的 31,485,952 次全部为扰动细胞，比第六轮多 3,072 次（0.00976%），相当于每个训练扰动细胞平均抽取 54.99 次。C 同时改变步数与对照目标的使用，仍然使用实测基础对照作输入。这里的预算计数指目标细胞抽样次数，算力和墙钟耗时另行报告。[第六轮训练归档](archive/repro6/README.md)

### 输入与选择机会的差异

ST 从指定细胞系的实测非靶向对照池抽取基础表达，再结合扰动输入生成目标表达。HepG2 的 4,976 个对照可用于 ST 的训练输入、推理输入及双方评分时的对照。A、B、D 也将对照纳入训练目标。第六轮 OCOO-T 以细胞系、扰动和噪声为生成输入，梯度更新和噪声生成均无需这批实测基础表达，训练期间的验证评分会使用真实对照。两种方法都关闭批次条件。解读绝对表达误差（MSE、MAE）时需要保留这一输入差异，影响方向和大小以实测为准。[第六轮训练](src/ocoot/train.py) · [公共评分器](src/ocoot/evaluate.py)

OCOO-T 有 140,808,961 个可训练参数，训练到第 61,490 步，4 卡用时约 38.7 小时。其验证阶段比较 3 个 EMA 检查点，对 CFG 强度与时间窗做 25 次限量筛选及 4 次全量精炼。ST 在固定预算内按下述规则选择权重与近零阈值。Arc 发布的 HepG2 few-shot 逐扰动表有 945 个标签，与本地 380 个测试靶标交集为 272 个。文献数值只作历史参考，正式差值由本地相同标签的逐扰动结果计算。[第六轮归档](archive/repro6/README.md) · [CFG 搜索结果](archive/repro6/calibration/all_results.json) · [Arc 逐扰动分数](https://huggingface.co/arcinstitute/ST-HVG-Replogle/blob/60c3810/fewshot/hepg2/eval_best.ckpt/hepg2_results.csv)

## 二、数据、训练与评分

| 第六轮集合 | 细胞数 | 靶标数 | 用途 |
| --- | ---: | ---: | --- |
| 训练，`split == 0` | 572,545 | 2,013 | HepG2、Jurkat、K562、RPE1 的扰动训练目标 |
| 验证，`split == 1` | 4,825 | 60 | HepG2 全量验证，含 2 个训练全局未见靶标 `NFKBIE`、`SMN2` |
| 测试，`split == 2` | 26,878 | 380 | HepG2 冻结测试，372 个靶标在其他细胞系的训练集中出现过，8 个全局未见 |
| 非靶向对照，`split == 3` | 39,165 | 1 | 各细胞系基础表达池，HepG2 有 4,976 个 |

适配器核验第六轮表达矩阵、标签、划分及 HVG 顺序的 SHA256。B 额外核对 2,023 个扰动靶标与蛋白特征的映射。三个缺失 ESM2 的训练靶标（`AC118549.1`、`QARS`、`TAZ`）及 `non-targeting` 使用缓存均值向量，各附一列独立身份指示，投影权重从零开始。验证与测试的扰动靶标均有 ESM2。one-hot 词表含留出靶标的身份，8 个全局未见测试靶标对应的投影列没有接受这些靶标的训练监督。所有训练目标行限于表中的训练集与配置选中的对照，基础表达入口只接受同细胞系对照。验证、测试扰动表达仅用于相应评分。[划分与条件特征](src/ocoot/state_compare/data.py)

### 训练与全量验证

调用 `arc-state==0.11.1` 的 `StateTransitionPerturbationModel`。双向 Llama 主干为 8 层、宽度 328、12 个注意力头、每头 64 维、FFN 3,072，关闭旋转位置编码。使用单层投影、隐空间基础表达残差、基因空间 ReLU 与上游 GeomLoss energy distance（`mmd_num_chunks=1`）。优化器为 Adam，梯度范数裁剪到 10。正式 CUDA 配置为 FP32 + TF32。部署环境检查上游组件的固定版本及随仓 Cell Eval 源码。[模型](src/ocoot/state_compare/model.py) · [依赖版本](pyproject.toml)

每个集合包含同一细胞系、同一靶标的 64 个目标细胞。训练按组大小加权，组内不足 64 时有放回抽样，基础表达从同系对照池独立抽取。种子 42 与全局步号决定全局抽样，四卡按完整集合均分为每卡 16 组。A、B、D 每 2,000 步在全部 4,825 个验证细胞上筛选一次，共 50 次。C 每 1,000 步和终步 7,687 验证，共 8 次。筛选统一用 `clamp0`，按 `PDCorr + mean(PDS_L1, PDS_L2, PDS_cos) − 10 × MSE` 最大选择检查点，同分保留首次达到的步数。最低验证能量距离 `val_energy` 与终态权重单独保存供诊断。推理按条件抽取同系对照，短尾块另取对照补至 64 后截回请求行，保留原始行序和基础细胞行号。[训练循环](src/ocoot/state_compare/training.py) · [推理与评测](src/ocoot/state_compare/evaluation.py)

### 验证冻结与配对比较

1. 在全量验证集上用选定检查点生成一份原始预测。用同一份预测计算 `0` 和 `0.05` 两个近零阈值，评分前统一截顶到 14.0。原始输出、极值、超界计数和比例均保留。
2. 对两个阈值应用第六轮的十个数值检查，包括 PDCorr ≥ 0.35，三项 PDS 的均值 ≥ 0.75、各项 ≥ 0.70，MSE ≤ 0.02，MAE ≤ 0.09，DEOver、DEPrec 均 ≥ 0.18，DirAgr ≥ 0.70。通过全部检查时选筛选分数更高者，同分取更小阈值。若均未通过，STATE 各组按预登记规则选择十项归一化短缺总和最小者，再按筛选分数和较小阈值破平，并标记 `all_checks_passed: false`。第六轮 OCOO-T 的正式配置关闭短缺回退，其归档候选通过了全部检查。汇报保留 STATE 的通过表与短缺值。[第六轮阈值配置](configs/repro6_postprocess.json) · [STATE 冻结规则](src/ocoot/state_compare/protocol.py)
3. 整组冻结成功后，各组在固定的 26,878 个测试行上生成一份预测，以同一份预测评分两个阈值。真实端与预测端均追加同一批 4,976 个真实 HepG2 对照，沿用第六轮 Cell Eval 0.8.2 与 pdex 0.3.0、靶基因排除、`epsilon=0` 及关闭 CPM filter 的设置。B、D 的测试行序与基础对照行号还须逐文件哈希相同。
4. 每张配对表含 `selected`（双方各自验证选定阈值，OCOO-T 为 0.05）、`clamp0`（双方为 0）、`floor_0p05`（双方为 0.05）。每种模式报告全体 380、其他细胞系已见 372、全局未见 8 个靶标，以及九项指标。PDS 先在完整候选库计算，再按靶标分层汇总。宏均值分别使用该侧有限值，差值和 95% 区间仅使用双方有限的成对扰动（`n_paired`）。配对 bootstrap 重采样 2,000 次，种子 42。此区间反映靶标间差异，训练随机性仅覆盖一个种子。8 靶标子组尤其应连同有效对数解读。[配对统计实现](src/ocoot/state_compare/evaluation.py)

## 三、已有参考分数

下表保留文献表 3 的历史 STATE 数值和本地 OCOO-T 冻结结果。正式 STATE 差值将由各组的逐扰动配对表给出。[论文表 3](https://arxiv.org/html/2606.12838v2#S4.T3) · [第六轮结果与区间](archive/repro6/results/REPORT.md)

| 指标 | STATE 文献值（参考） | OCOO-T 第六轮（验证选定 `0.05`） | OCOO-T 第六轮（`clamp0`） |
| --- | ---: | ---: | ---: |
| PDCorr ↑ | 0.437 | 0.43833 | 0.44006 |
| MSE ↓ | 0.00640 | 0.00808 | 0.00803 |
| MAE ↓ | 0.055 | 0.06088 | 0.06068 |
| PDS L1 ↑ | 0.788 | 0.84846 | 0.84798 |
| PDS L2 ↑ | 0.802 | 0.86841 | 0.86825 |
| PDS cosine ↑ | 0.676 | 0.80370 | 0.80417 |
| DEOver ↑ | 0.196 | 0.27390 | 0.20544 |
| DEPrec ↑ | 0.193 | 0.25743 | 0.10606 |
| DirAgr ↑ | 0.778 | 0.84260 | 0.84458 |

## 四、实际运行顺序

### 环境与只读审计

本机仓库根目录的 `.venv` 已基于第六轮 Conda 环境安装 STATE 和随仓 Cell Eval。在仓库根目录执行下列命令可再次核验四组，`audit` 只输出 JSON，不创建运行目录。

```bash
source .venv/bin/activate
python -m pip check
python scripts/cmp_state_study.py audit --include-budget
```

新机器可用以下命令重建环境，按仓库说明准备 `data/processed` 后再运行审计。审计会读取真实表达文件以校验哈希、构造随机模型以核对参数，不作优化或预测。[数据准备说明](README.md)

```bash
conda activate ocoo-t
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -e '.[state]' ./paper/cell_eval_reference
python -m pytest -q
```

核对 `feature_dim`、`model.trainable_parameters` 与上表一致，B 的 `missing_target_indicators` 为 4。A、B、D 的 `training_budget.total_cell_draws` 为 409,600,000，C 为 31,485,952。B、D 的 `model.shared_initialization_sha256` 相同，真实缓存和种子 42 的值为 `604e79d447064c3a7b4210f74211298188340bccb2a16e38dbe0573819841d89`。可用 `nvidia-smi` 查看启动时的设备占用。

**本次启动前核验（2026-12-02）**

- 本机环境通过 `pip check`，全仓 102 项测试通过，含 14 项 STATE 专项测试。专项用例覆盖 SIGTERM 断点与连续训练的逐权重比较、验证与测试各自的 DE 中断续跑、错写 MSE 且同步更新其文件哈希、已封存文件损坏、提前测试拦截及四组合成数据的联合冻结与直接配对。[回归用例](tests/test_state_comparison.py)
- 四组正式配置均通过真实缓存的只读审计，表中的维度、参数量、抽样预算、对照数与共有权重哈希已核对。用两份 OCOO-T 归档 CSV 各自重新计算 380 个靶标的九项宏平均，均在绝对容差 `1e-10` 内复现归档摘要。
- 在本机 4 × A100 40 GB 上，以全合成表达和扰动特征对 B、D 各执行两次优化更新。使用正式输入宽度、全部主干层、每卡 16 × 64 个细胞及 FP32 + TF32，缩短了预热与总步数。两组均完成前后向、Adam、验证与检查点写入，组内四个进程的最终参数哈希一致。真实 Replogle–Nadig 训练和 STATE 测试集评分留待正式运行。

### 训练、联合冻结、测试

默认三组按 A、B、D 顺序共用四卡。以下三步按顺序分别运行，第一步完成所有入组模型的训练，第二步锁定所有组的验证选择，第三步才开始测试。

```bash
python scripts/cmp_state_study.py train --workers 4
python scripts/cmp_state_study.py freeze
python scripts/cmp_state_study.py test
```

若要加入 C，从第一步起在上述三条命令中均添加 `--include-budget`。使用其他运行根目录时，所有阶段传入同一 `--runs-root`。启动时登记组别与卡数，训练续跑使用同一命令。新建独立实验可另选运行根目录。单组入口仍可用于独立研究，已登记的组通过单组入口测试也会校验联合冻结记录。正式组在同一轮享有相同的验证选择机会，B、D 均按登记预算跑完。若另做学习率搜索，需预先给两种编码相同搜索空间与预算，独立记录结果。

每组每 100 步、首步、验证步及收到停止信号时写训练统计。用 `energy`、`lr`、`grad_norm_mean`、`grad_clip_fraction`、`val_energy`、`best_step`、`raw_max` 和 `above_eval_max_count` 跟踪训练与截顶情况。可用稳定训练窗口的 `steps_per_sec` 估算剩余训练时间，另计剩余全量验证、检查点写入与 DE 评分。归档中的 `fit_seconds` 给出实际拟合耗时。每组每个模型权重文件约 137–141 MB，长期组若两套最佳记录连续刷新 50 次，单组历史权重可达约 14 GB，另外还需容纳优化器断点、预测与 DE 文件。

```bash
tail -n 20 runs/cmp_state_onehot/events.jsonl
rg '"stage": "validation"' runs/cmp_state_onehot/events.jsonl | tail -n 5
```

### 中断恢复与产物核验

| 状态 | 同一命令续跑时的行为 |
| --- | --- |
| 训练收到 `SIGTERM` / `SIGINT` 或被抢占 | 正常收到停止信号时，训练在当前步结束后原子写入 `last.pt`，整组入口停止。强制终止后从最近一次已写完的断点恢复。核对协议、卡数和精度，按全局步号恢复抽样与学习率。 |
| 验证或测试生成原始样本时中断 | 先在临时目录写三个 NPY 文件及 `samples.json`，整批发布后评分。若从未发布，则重试该阶段的生成。首次评分前在组根目录独立登记样本清单哈希。已登记的原始样本损坏、清单被替换或整个划分目录丢失时停止并报错，需从已核验备份恢复。 |
| 已有原始样本，DE 或配对汇总中断 | 先校验样本哈希、行序、对照来源、张量类型/形状及原始统计。每个阈值单独在空目录计分，验证七个文件与九项宏平均后发布。续跑复用验证通过的阈值。未最终冻结或结案的阶段如发现无清单、文件不符、样本或阈值绑定错误、摘要与逐扰动值不符，则将该阈值移至同目录的 `.floor_*.rejected-*`，用原始样本只重算该阈值。 |
| 已写入 `validation/selection.json` 或 `test/complete.json` 后发现文件变化 | 对应阶段已封存，重跑会复核原始样本、逐阈值证据与上层记录，并报告差异。恢复可信备份后可再次核验。确认完整的阶段可重复执行。 |
| 训练出现非有限值、验证低于检查线、或有预测高于 14.0 | 非有限损失或梯度会中止训练，保留日志与最近断点以定位。对有限值如实报告未通过项目、短缺、原始极值和被截顶比例，采用登记的规则完成原实验。 |

各组产物如下。验证与测试的 `floor_0/`、`floor_0.05/` 各自包含 `manifest.json`。清单绑定样本清单 SHA256、当前阈值、截顶值及七个文件的 SHA256，分别为 `results.csv`、`agg_results.csv`、`summary.json`、`population_counts.json`、`real_indices.npy`、`pred_de.csv`、`real_de.csv`。续跑按预期靶标逐一对齐，复算九项宏平均，与摘要按第六轮绝对容差 `1e-10` 核对。[评分完整性实现](src/ocoot/state_compare/artifacts.py)

| 路径 | 记录内容 |
| --- | --- |
| 每组 `protocol.json`、`training_complete.json` | 解析后配置、代码/数据/先验/初始化指纹、版本、训练预算与实际卡数和耗时。完成记录绑定最佳筛选分、最低验证能量及终态三个检查点。 |
| 每组 `events.jsonl`、`screen/step_*/`、`checkpoints/`、`last.pt` | 训练/验证轨迹、六项筛选指标、各次刷新的最佳权重、终态权重及含 Adam 状态的续跑断点。 |
| 每组 `validation/`、`test/` | 各有 `indices.npy`、`basal_indices.npy`、`prediction_raw.npy`、`samples.json` 及两个阈值目录。组根目录的 `validation_samples.json`、`test_samples.json` 分别登记对应样本清单的 SHA256。 |
| 每组 `validation/selection.json`、`test_plan.json` | 验证原始统计、两阈值的检查与选择、全部阈值证据。测试计划绑定验证选择、检查点、参考 CSV 及固定阈值。 |
| 每组 `test/comparison.csv`、`test/complete.json` | STATE 减第六轮 OCOO-T 的 81 行配对结果，以及测试摘要和逐文件校验值。每个阈值预期含 26,878 个真实扰动细胞、26,878 个生成细胞和 4,976 个共享对照。 |
| `runs/cmp_state_study/{design,frozen,complete}.json` | 登记设计、每组协议/训练/验证选择的联合冻结哈希、各组最终结果和编码对比表哈希。 |
| `runs/cmp_state_study/esm2_vs_onehot.csv` | **B 减 D** 的 81 行直接配对结果。主比较看 `clamp0`，`selected` 与 `floor_0p05` 为敏感性分析。 |

### 汇报与交付

整组 `test` 完成后，再执行同一条 `test` 命令会核对已封存结果。以下命令从登记的组名与目录读取产物，可用于查看每组相对 OCOO-T 的主结果，以及 B 对 D 的固定阈值差异。

```bash
python - <<'PY'
import json
from pathlib import Path
import pandas as pd

root = Path("runs")
study = root / "cmp_state_study"
design = json.loads((study / "frozen.json").read_text())["design"]
for group, member in design["groups"].items():
    run = root / member["directory"]
    training = json.loads((run / "training_complete.json").read_text())
    selection = json.loads((run / "validation/selection.json").read_text())
    print(group, member["config"]["experiment_name"], "best step", training["best"]["step"],
          "validation floor", selection["zero_floor"], "all checks", selection["all_checks_passed"])
    table = pd.read_csv(run / "test/comparison.csv")
    rows = table.query("comparison == 'selected' and subset == 'all'")
    print(rows[["metric", "state", "ocoot_repro6", "state_minus_ocoot_paired",
                "n_paired", "ci_low", "ci_high"]].to_string(index=False))
contrast = pd.read_csv(study / "esm2_vs_onehot.csv")
print(contrast.query("comparison == 'clamp0'")[[
    "subset", "metric", "esm2", "onehot", "esm2_minus_onehot_paired",
    "n_paired", "ci_low", "ci_high"]].to_string(index=False))
PY
```

正式报告同时列出各组实际资源、预算、最佳筛选步与最佳能量步、验证选中阈值及短缺、测试截顶比例。保留各组相对 OCOO-T 和 B 相对 D 的三种模式、三个子组、九项指标、有限配对数及区间。MSE、MAE 的负差表示左侧误差更低，其余七项的正差表示左侧指标更高。
