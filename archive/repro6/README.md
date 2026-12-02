# 第六轮结果归档

训练于第 55 个 epoch 早停，共 61,490 个优化步，用时约 38.7 小时。配对验证选中 34,000 步的 `best_denoise.pt`（EMA 0.9996）。完整验证选定双 CFG 强度 1.05、时间窗 [0.05, 0.90] 和表达阈值 0.05，八项检查全部通过。正式测试覆盖 26,878 个细胞、380 个扰动。

- [冻结测试报告](results/REPORT.md) · [论文对照 CSV](results/benchmark_comparison.csv) · [逐扰动分数](test_full_postprocess/metrics/results.csv)
- [同批样本 clamp0 报告](results_clamp0/REPORT.md) · [逐扰动分数](test_full_clamp0/metrics/results.csv)
- [8 个全局未见扰动的逐项分数](results/globally_unseen_metrics.csv)
- [验证选型审查](calibration/postprocessing/review.json) · [完整验证指标](validation_full_postprocess/metrics/summary.json)
- [训练核验](training_completion_verification.json) · [测试核验](test_completion_verification.json) · [压缩事件日志](events.jsonl.gz) · [训练曲线](progress.png)

归档中的配置路径、检查点路径和 SHA256 来自原始运行，用于标识历史产物。重新运行请使用仓库根目录 [README](../../README.md) 中的命令。
