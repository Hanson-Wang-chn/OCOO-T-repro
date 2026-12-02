# 第六轮实现说明

本项目实现论文 v2 表 3 的短面板 Replogle–Nadig 实验。主干为 12 层、宽 768、12 头，使用 AdaLN-Zero、RMSNorm、QK-RMSNorm、SwiGLU 和 32 个条件 token。2,000 个固定高变基因各对应一个 token。使用冻结的 5,120 维 ESM2 嵌入，缺失基因先按 HGNC 中唯一的别名映射，仍未命中时使用均值嵌入及可学习的缺失身份。 [论文 v2](OCOO-T_v2.pdf)

- Rectified Flow 路径为 `z(t) = t*x + (1-t)*epsilon`。速度目标是 `x-epsilon`，用均方速度损失训练。 `epsilon` 的标准差为 0.75，`t` 由 `sigmoid(N(-0.8, 0.8²))` 得到。
- SwiGLU 隐藏宽度按 JiT 参数匹配约定为 2,048。中间六层使用 attention、投影及 SwiGLU dropout。遗传扰动与基因身份共用冻结 ESM2 表，学习各自的线性投影。时间编码只在网络输入侧放大 100 倍。
- 固定表达输入顺序、训练仅使用训练划分、按原始 `gem_group` 保存批次标签。第六轮关闭 batch 条件，并使用显式留出的细胞系与扰动组合进行验证和测试。
- 校准使用论文 Eq. 11 的双条件 CFG。完整验证选择零阈值。阈值 0.05 将小于 0.05 的表达置零，阈值 0 将负值截断为零。
- 正式评估使用随仓库保存的 Cell Eval 0.8.2 与 pdex 0.3.0，关闭 CPM filter，使用 `epsilon=0`。指标按扰动聚合，报告使用 2,000 次扰动级 bootstrap 给出 95% 区间。

## 数据与依赖来源

- 原始数据来自 Arc Institute 的公开 Replogle–Nadig 发布。下载脚本验证 PerturbDiff 压缩数据与 Arc 发布的解压文件具有相同的 SHA256。 [Arc Institute 数据](https://huggingface.co/datasets/arcinstitute/Replogle-Nadig-Preprint) · [固定版本和哈希](../data/raw/manifest.json)
- HVG 列表与数据划分来自 PerturbDiff。随附的划分文件与许可证记录在 `paper/perturbdiff_reference/`。 [PerturbDiff](https://github.com/DeepGraphLearning/PerturbDiff)
- ESM2 权重来自 UCE 数据镜像，HGNC 表来自公开快照，二者均固定 SHA256。 [固定版本和哈希](../data/raw/manifest.json)
- 指标实现使用 [Cell Eval 随附源码](cell_eval_reference/README.md)。
