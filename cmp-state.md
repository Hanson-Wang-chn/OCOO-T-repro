# STATE 与 OCOO-T 的 Replogle–Nadig 对照

本实验在第六轮的 HepG2 留出条件上，从随机初始化训练 Arc 的 State Transition（ST）模型。给定细胞系、扰动靶基因和所需细胞数，模型生成固定顺序的 2,000 个高变基因（HVG）的单细胞 log1p 表达。两种方法由同一份 Cell Eval 逐扰动评分。当前分支 `cmp/state` 基于第六轮归档提交 `3287b87`，本地正式 STATE 分数待训练后填入。 [第六轮冻结报告](archive/repro6/results/REPORT.md) · [Arc ST-HVG HepG2 配置](https://huggingface.co/arcinstitute/ST-HVG-Replogle/blob/60c3810/fewshot/hepg2/config.yaml)

## 审核时值得关注的选择

1. **ST 可以读取实测对照表达。** ST 从目标细胞系的非靶向对照中抽取一组细胞，预测扰动后的细胞群。第六轮 OCOO-T 使用细胞系和靶基因条件，从噪声开始生成。这里比较两种方法在各自输入条件下预测同一批扰动的能力。ST 的额外基础表达信息也会影响差异的解释。ST 用细胞系选择对照池，模型没有额外的细胞系嵌入。两者都关闭 `gem_group` 批次条件。 [ST 适配](src/ocoot/state_compare/model.py) · [第六轮配置](configs/repro6_main.yaml)
2. **主实验共享扰动先验。** `esm2` 使用第六轮冻结的 5,120 维靶基因蛋白向量。三个缺少 ESM2 的训练靶标沿用缓存均值，各加一个独立身份分量，投影初值为零。全部验证和测试靶标均有 ESM2 覆盖。ST 的可训练参数随机初始化。OCOO-T 还用 ESM2 编码输出基因身份，ST 通过固定的 2,000 维输出层区分基因。可选的 `onehot` 实验采用 Arc HepG2 模型的离散靶标编码，沿用同一架构、对照池、训练预算和评分。词表覆盖所有 2,023 个公开的扰动标签，训练全局未见的标签在 one-hot 投影中没有该靶标的监督信号。 [数据适配](src/ocoot/state_compare/data.py) · [第六轮 ESM2 构建](scripts/prepare_data.py)
3. **对齐训练中使用的扰动细胞数量。** 主配置为 61,490 个更新步，每步 8 组 × 64 个扰动细胞，共 31,482,880 次扰动细胞抽样，对应第六轮实际步数和全局批量。ST 每步另抽 512 个对照细胞。Arc 发布配置使用 100,000 步，且允许对照细胞作为目标。这里将监督目标限制为第六轮训练扰动细胞。两种架构的计算量、采样方法和验证选型开销仍有差异。训练完成记录包含耗时、设备、卡数和可训练参数量。 [ST 配置](configs/cmp_state.yaml) · [第六轮训练记录](archive/repro6/README.md) · [Arc 发布配置](https://huggingface.co/arcinstitute/ST-HVG-Replogle/blob/60c3810/fewshot/hepg2/config.yaml)

Arc 发布的 HepG2 few-shot 逐扰动测试表有 945 个标签，与本实验 380 个测试靶标仅重合 272 个。本实验使用官方 Python 模型类和损失，在本地划分上重新学习权重。文献表 3 的 STATE 行可作历史参考。 [Arc 逐扰动结果](https://huggingface.co/arcinstitute/ST-HVG-Replogle/blob/60c3810/fewshot/hepg2/eval_best.ckpt/hepg2_results.csv) · [OCOO-T 论文表 3](https://arxiv.org/html/2606.12838v2#S4.T3)

## 数据与模型

| 集合 | 细胞数 | 扰动数 | 用途 |
| --- | ---: | ---: | --- |
| 训练 | 572,545 | 2,013 | 四种细胞系的训练扰动表达，含部分 HepG2 条件 |
| 验证 | 4,825 | 60 | HepG2 检查点选择和表达阈值选择，含 2 个训练全局未见靶标 |
| 测试 | 26,878 | 380 | HepG2 冻结测试，其中 372 个靶标在其他训练细胞系出现过，8 个全局未见 |
| 非靶向对照 | 39,165 | 1 | 分细胞系的基础表达池，HepG2 有 4,976 个 |

适配器直接读取 `scripts/prepare_data.py` 生成的缓存，保留原始行号、HVG 顺序和 log1p 量纲。启动时核验表达矩阵、细胞条件和划分的哈希。ESM2 实验还核验靶标与已知蛋白向量的对应关系。字节校验读取完整文件，训练中的目标表达索引只来自 `split == 0`。训练、验证和测试预测的基础表达索引只来自同细胞系的 `split == 3`。 [PerturbDiff 留出清单](paper/perturbdiff_reference/configs/data/perturb_data/replogle.yaml) · [数据访问器](src/ocoot/data.py)

一个训练集合内的细胞有相同的细胞系和靶基因。每步按各条件的训练细胞数抽取条件，然后在条件内均匀抽取 64 个真实扰动细胞，另从同系对照池独立抽取 64 个对照。细胞数不足时在组内有放回抽样。每个训练细胞在期望上权重相同。随机种子和优化步共同决定全局抽样，多卡按完整集合分片。推理按条件分组，末组按真实长度运行，输出按请求行号还原。保存的每一行预测均可追溯到作为输入的对照行。 [采样实现](src/ocoot/state_compare/data.py) · [预测和配对比较](src/ocoot/state_compare/evaluation.py)

模型使用 `arc-state==0.11.1` 的 `StateTransitionPerturbationModel`。沿用 Arc HepG2 的双向 Llama 主干、8 层、宽度 328、12 个注意力头、每头 64 维、前馈宽度 3,072 和隐空间残差。输入与输出为 HVG 表达，模型在基因空间的输出头使用 ReLU。训练使用上游 GeomLoss 能量距离，在每个条件内比较未配对的两个集合，再对集合取均值。优化器由上游模型创建，为 Adam，学习率 0.001，梯度范数上限 10。CUDA 前向使用 BF16 混合精度，距离和验证预测使用 FP32。主配置有 35,243,960 个可训练参数。 [上游发布版本](https://pypi.org/project/arc-state/0.11.1/) · [本地训练循环](src/ocoot/state_compare/training.py)

## 环境、核验与启动命令

在仓库根目录，从第六轮的 Python 3.11 环境创建独立虚拟环境。这样可以沿用已安装的 PyTorch 2.8.0 + CUDA 12.8。项目的 `state` 可选依赖固定模型、Transformers 和 GeomLoss 等版本，Cell Eval 使用仓库内的源码。

```bash
conda activate ocoo-t
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -e '.[state]' ./paper/cell_eval_reference
python -m pip check
python scripts/cmp_state.py audit
python -m pytest -q tests/test_state_comparison.py
```

`audit` 打印样本数、特征维度、数据与代码指纹及软件版本。对于已有本仓库的完整 `data/processed/` 缓存，可直接运行。新检出可按第六轮 README 下载并预处理一次。其他缓存位置使用 `--data-dir /path/to/processed`。 [第六轮环境和数据准备](README.md#环境与数据) · [运行入口](scripts/cmp_state.py)

审核通过后，四张 A100 的正式运行命令如下。三个阶段默认都使用 `runs/cmp_state_esm2/`。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=4 scripts/cmp_state.py train
python scripts/cmp_state.py freeze
python scripts/cmp_state.py test
```

单卡可用 `python scripts/cmp_state.py train`。多卡数须整除全局 8 个集合。训练每 1,000 步以及每次验证后原子保存 `last.pt`。中断后用相同命令续跑，恢复权重、Adam 状态、步数与最佳检查点，并按恢复步数重建抽样。续跑须使用相同的协议、卡数和精度。进度见运行目录中的 `events.jsonl`。自定义配置使用 `--config` 和独立的 `--run-dir`，三个阶段传入相同参数。

如需评估 one-hot 编码，将 `--encoding onehot` 加到以上三个阶段的各条命令末尾。默认结果目录自动改为 `runs/cmp_state_onehot/`。两种编码各自在验证集选型，再对完整 380 个条件评分。

## 验证、冻结和评分

- 每 5,590 步在同一批 60 个验证条件上筛选检查点，共 11 次。每个条件最多生成 24 个细胞，真实参考使用该条件全部验证细胞。按第六轮的 `PDCorr + mean(PDS_L1, PDS_L2, PDS_cos) − 10 × MSE` 选最高分，同分保留较早检查点。预测对照抽样种子为 4242，在各候选间固定。 [第六轮选型计划](configs/repro6_postprocess.json)
- `freeze` 使用最佳检查点，对全部 4,825 个验证细胞预测一次。在这批输出上同时比较阈值 0 和 0.05，优先选择通过第六轮验证检查线的候选，再按同一评分排序，同分优先 0。若两个阈值均有未通过项，保留最高分候选及所有检查结果，让表现较弱的比较方法也能完整报告。阈值和检查点哈希写入 `validation/selection.json`。
- `test` 核验选择记录，在生成前写入 `test_plan.json`，按每个扰动的真实样本数生成共 **26,878 × 2,000** 的预测矩阵。预测只使用测试元数据和随机抽取的同系对照表达。评分时预测端和真实端均追加同一批 4,976 个真实 HepG2 对照。程序在首次评分前保存原始预测、行索引及其校验值。验证选定阈值与 `clamp0` 共用这些预测，评分中断后也从同一批预测继续。 [第六轮评分函数](src/ocoot/evaluate.py) · [冻结流程](src/ocoot/state_compare/protocol.py)
- 九项指标全部经同一份 Cell Eval 0.8.2 与 pdex 0.3.0 计算，保持原有靶基因处理、`epsilon=0`、关闭 CPM filter 和逐扰动聚合。基于伪批量表达的误差按条件比较群体均值。PDS 始终使用完整 380 个测试条件作为候选库。得到逐条件分数后才统计 372 个已见靶标和 8 个全局未见靶标的子组结果。 [评分设置](paper/implementation_notes.md) · [八个全局未见靶标](archive/repro6/results/globally_unseen_metrics.csv)

主要产物如下。

| 运行目录下的路径 | 内容 |
| --- | --- |
| `protocol.json`、`training_complete.json` | 数据与代码哈希、解析后的配置、步数、训练预算和最佳权重 |
| `screen/step_*/`、`validation/selection.json` | 各检查点筛选分数、两个阈值的全量验证结果与冻结选择 |
| `test/indices.npy`、`test/basal_indices.npy`、`test/prediction_raw.npy`、`test/samples.json` | 预测行对应的测试索引、对照来源、模型输出及首次评分前写入的校验值 |
| `test/floor_*/results.csv`、`summary.json`、`population_counts.json` | 对应阈值下的逐扰动分数、宏平均和真实/生成/对照数 |
| `test/comparison.csv` | STATE 与第六轮的两组配对比较，含全体和两个靶标子组 |
| `test/complete.json` | 冻结选择、两组正式分数、预测与评分文件的校验值 |

`comparison.csv` 的 `selected` 行将各模型独立验证选定的结果相配，`clamp0` 行将两者阈值均为 0 的结果相配。差值方向为 **STATE − OCOO-T**。MSE、MAE 越低越好，其余七项越高越好。单模型均值使用其所有有效扰动，差值只使用两侧同时有定义的扰动，并列出三个有效样本数。95% 区间对逐扰动差值做 2,000 次配对 bootstrap，种子 42。它衡量这一次训练下不同扰动带来的变动，8 个靶标的子组区间宜结合逐项分数阅读。

## 已有数值与审核状态

下表的 STATE 列来自 OCOO-T v2 表 3。第六轮两列来自同一批本地生成样本。正式 ST-HVG 结果将由 `test/comparison.csv` 给出。 [论文表 3](https://arxiv.org/html/2606.12838v2#S4.T3) · [第六轮结果与区间](archive/repro6/results/REPORT.md)

| 指标 | STATE 文献值 | OCOO-T 第六轮，验证选定阈值 0.05 | OCOO-T 第六轮，clamp0 |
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

审核阶段已分别核验两种编码的真实第六轮缓存，安装 STATE 可选依赖后的全仓库测试共 95 项通过。合成数据覆盖对照来源、留出表达隔离、尾组与行序、检查点恢复、验证冻结、评分中断后复用同批预测、九项 Cell Eval 指标及配对汇总。四张 A100 上另用合成数据按正式架构、2,000 个输出基因、每步 512 个扰动细胞运行了两个 DDP 优化步，完成验证和保存，并核对了各进程的参数更新。真实数据上的收敛和测试性能待正式运行。 [回归测试](tests/test_state_comparison.py)
