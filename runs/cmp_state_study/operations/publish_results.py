"""Verify formal STATE results and publish the experiment record once all stages succeed."""
import fcntl
import json
import math
import os
from pathlib import Path

import pandas as pd

from monitor import DOC, GROUPS, OPS, ROOT, RUNS, START, END, STUDY, hours, phase_rows
from ocoot.evaluate import METRICS
from ocoot.runtime import file_sha256
from ocoot.state_compare.artifacts import checked_samples, floor_evidence
from ocoot.data import BenchmarkData

BEGIN_REPORT = "<!-- state-results-start -->"
END_REPORT = "<!-- state-results-end -->"
MODES = ("selected", "clamp0", "floor_0p05")
SUBSETS = {"all": ("全体", 380), "seen_in_other_lines": ("其他细胞系已见", 372), "globally_unseen": ("全局未见", 8)}


def load(path):
    return json.loads(path.read_text())


def verify_hashes(directory, hashes):
    for name, digest in hashes.items():
        if file_sha256(directory / name) != digest:
            raise ValueError(f"Hash verification failed: {directory / name}")


def checked_table(path, left, right):
    frame = pd.read_csv(path)
    expected = {(m, s, n) for m in MODES for s in SUBSETS for n in METRICS.values()}
    assert len(frame) == len(expected) and set(zip(frame.comparison, frame.subset, frame.metric)) == expected, path
    for subset, (_, count) in SUBSETS.items():
        sub = frame.loc[frame.subset == subset]
        assert (sub.n_targets == count).all(), (path, subset)
        assert (sub.n_paired <= sub[[f"n_{left}", f"n_{right}"]].min(axis=1)).all(), path
    return frame


def collect():
    phases = phase_rows()
    assert phases[-1][1:3] == ["test", "0"], phases
    study_complete = load(STUDY / "complete.json")
    assert file_sha256(STUDY / "frozen.json") == study_complete["freeze_sha256"]
    assert file_sha256(STUDY / "esm2_vs_onehot.csv") == study_complete["esm2_vs_onehot_sha256"]
    joint = load(STUDY / "frozen.json")
    assert set(joint["selections"]) == set(GROUPS)
    assert joint["design"] == load(STUDY / "design.json")
    assert joint["design"]["training_workers"] == 4
    data = BenchmarkData(ROOT / "data/processed")
    final = {}
    for arm, dirname in GROUPS.items():
        run = RUNS / dirname
        sealed = joint["selections"][arm]
        verify_hashes(run, {"protocol.json": sealed["protocol_sha256"],
                            "training_complete.json": sealed["training_sha256"],
                            "validation/selection.json": sealed["selection_sha256"],
                            "test/complete.json": study_complete["group_results_sha256"][arm]})
        protocol = load(run / "protocol.json")
        fit = load(run / "training_complete.json")
        assert fit["step"] == 100000 and fit["world_size"] == 4 and fit["precision"] == "fp32-tf32"
        assert fit["protocol"] == sealed["protocol_sha256"]
        assert fit["trainable_parameters"] == protocol["model"]["trainable_parameters"]
        assert fit["total_cell_draws"] == 409600000
        for kind in ("best", "best_val_energy", "final_checkpoint"):
            verify_hashes(run, {fit[kind]["file"]: fit[kind]["sha256"]})
        selection = load(run / "validation/selection.json")
        test = load(run / "test/complete.json")
        assert selection["step"] == fit["best"]["step"] and test["plan"]["step"] == selection["step"]
        assert test["plan"]["selection_sha256"] == sealed["selection_sha256"]
        assert test["plan"]["reference_sha256"] == joint["design"]["round6_reference_sha256"]
        assert test["plan"]["zero_floor"] == selection["zero_floor"]
        for split, record, expected_cells in (("validation", selection, 4825), ("test", test, 26878)):
            directory = run / split
            receipt = load(run / f"{split}_samples.json")
            verify_hashes(directory, {**record["sha256"], "samples.json": receipt["samples_sha256"]})
            sample = load(directory / "samples.json")
            assert sample["raw_stats"] == record["raw_stats"]
            indices, _, _ = checked_samples(directory, data, split, sample["plan"], 14.0)
            assert len(indices) == expected_cells
            for floor in (0.0, 0.05):
                evidence = {"samples_sha256": receipt["samples_sha256"], "zero_floor": floor, "eval_max_value": 14.0}
                summary, _ = floor_evidence(directory / f"floor_{floor:g}", data, indices, evidence)
                if split == "validation":
                    saved = next(c for c in selection["candidates"] if c["zero_floor"] == floor)["metrics"]
                else:
                    saved = test["metrics"]["floor_0p05" if floor else "clamp0"]
                assert summary == saved
        comparison = checked_table(run / "test/comparison.csv", "state", "ocoot")
        for mode in MODES:
            table = comparison[(comparison.comparison == mode) & (comparison.subset == "all")].set_index("metric")
            assert all(math.isclose(row.state, test["metrics"][mode][metric], rel_tol=0, abs_tol=1e-10)
                       for metric, row in table.iterrows())
        final[arm] = (fit, selection, test, comparison)
    proofs = [final[g][2]["sha256"] for g in ("B", "D")]
    assert all(proofs[0][name] == proofs[1][name] for name in ("indices.npy", "basal_indices.npy"))
    contrast = checked_table(STUDY / "esm2_vs_onehot.csv", "esm2", "onehot")
    for g, role in (("B", "esm2"), ("D", "onehot")):
        col = final[g][3].set_index(["comparison", "subset", "metric"]).state
        for row in contrast.itertuples():
            current = getattr(row, role)
            independent = col[row.comparison, row.subset, row.metric]
            assert (pd.isna(current) and pd.isna(independent)) or math.isclose(current, independent, rel_tol=0, abs_tol=1e-10)
    return final, contrast, phases


def value(x):
    return "—" if pd.isna(x) else f"{x:.5f}"


def interval(row, delta):
    if not row["n_paired"]:
        return "—"
    diff = row[delta]
    return f"{diff:+.5f} [{row['ci_low']:+.5f}, {row['ci_high']:+.5f}]"


def detailed_table(title, frame, *, left, right, delta):
    lines = ["", "<details>", f"<summary>{title}</summary>", "",
             "| 模式 | 测试子组 | 指标 | 左侧 | 右侧 | 左侧 − 右侧 [95% 区间] | 有效对数 |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        if mode not in set(frame.comparison):
            continue
        for record in frame[frame.comparison == mode].to_dict("records"):
            subset = SUBSETS[record["subset"]][0]
            lines.append(f"| `{mode}` | {subset} | {record['metric']} | {value(record[left])} | "
                         f"{value(record[right])} | {interval(record, delta)} | {record['n_paired']}/{record['n_targets']} |")
    return lines + ["", "</details>", ""]


def render(final, contrast, phases):
    lines = [BEGIN_REPORT, "## 最终结果", "",
             "A、B、D 各完成 100,000 步。每组均在联合冻结后评分。已复核三组检查点、冻结样本、两个阈值的文件与宏平均、81 行逐扰动配对汇总和整组完成记录。", "",
             "| 组 | 拟合耗时 | 可训练参数 | 最佳筛选步 | 最低验证能量步 | 验证阈值 | 检查 | 短缺 | 测试原始最大值 | 超过 14 |",
             "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
    for group, (fit, selection, test, _) in final.items():
        floor = selection["zero_floor"]
        chosen = next(c for c in selection["candidates"] if c["zero_floor"] == floor)
        fails = [k for k, passed in chosen["checks"].items() if not passed]
        checks = "全部通过" if not fails else "未通过 " + "、".join(fails)
        stats = test["raw_stats"]
        lines.append(f"| {group} | {hours(fit['fit_seconds'])} | {fit['trainable_parameters']:,} | {fit['best']['step']:,} | "
                     f"{fit['best_val_energy']['step']:,} | {floor:g} | {checks} | {chosen['shortfall']:.5f} | "
                     f"{stats['raw_max']:.4f} | {stats['above_eval_max_count']:,}（{stats['above_eval_max_fraction']:.4%}） |")
    lines.extend(["", "### 各组与第六轮 OCOO-T", "",
                  "下表来自全体 380 个测试靶标的 `selected` 模式，双方采用各自验证选定的阈值。宏平均采用各侧有效值，括号中的 95% 区间基于成对扰动 bootstrap。MSE、MAE 的负差表示 STATE 误差较低。其余指标的正差表示 STATE 分数较高。", "",
                  "| 指标 | OCOO-T | A | A − OCOO-T [95% 区间] | B | B − OCOO-T [95% 区间] | D | D − OCOO-T [95% 区间] |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    tables = {g: result[3].query("comparison == 'selected' and subset == 'all'").set_index("metric") for g, result in final.items()}
    for metric in METRICS.values():
        cells = [metric, value(tables["A"].loc[metric, "ocoot_repro6"])]
        for group in GROUPS:
            row = tables[group].loc[metric]
            cells += [value(row.state), interval(row, "state_minus_ocoot_paired")]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "### ESM2 编码效应（B 减 D）", "",
                  "主对比固定双方 `clamp0`。B、D 的测试请求行号及作为基础表达的对照行号逐文件一致。8 个全局未见靶标按指标报告有效配对数，区间反映靶标重采样。", "",
                  "| 测试子组 | 指标 | B ESM2 | D one-hot | B − D [95% 区间] | 有效对数 |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for row in contrast.query("comparison == 'clamp0'").itertuples():
        lines.append(f"| {SUBSETS[row.subset][0]} | {row.metric} | {value(row.esm2)} | {value(row.onehot)} | "
                     f"{interval(row._asdict(), 'esm2_minus_onehot_paired')} | {row.n_paired}/{row.n_targets} |")
    lines.extend(["", "### 完整配对结果", "",
                  "各模型相对 OCOO-T 的三种模式保留 380/372/8 子组和每项有效配对数。"])
    for group in GROUPS:
        lines.extend(detailed_table(f"{group} 与第六轮 OCOO-T", final[group][3], left="state",
                                    right="ocoot_repro6", delta="state_minus_ocoot_paired"))
    lines.extend(detailed_table("B 与 D 的阈值敏感性", contrast.query("comparison != 'clamp0'"),
                                left="esm2", right="onehot", delta="esm2_minus_onehot_paired"))
    lines.extend(["", "配对 CSV 保留全精度数值。"
                  "各模型的 `test/complete.json` 包含两个阈值的原始样本和评分哈希。[整组完成记录](runs/cmp_state_study/complete.json) · "
                  "[A 与 OCOO-T](runs/cmp_state_onehot/test/comparison.csv) · "
                  "[B 与 OCOO-T](runs/cmp_state_esm2/test/comparison.csv) · "
                  "[D 与 OCOO-T](runs/cmp_state_onehot_matched/test/comparison.csv) · "
                  "[B 与 D](runs/cmp_state_study/esm2_vs_onehot.csv)",
                  "", "阶段日志（北京时间）", "",
                  "| 时间 | 阶段 | 状态 | 日志 |", "| --- | --- | --- | --- |"])
    for timestamp, stage, status, path in phases:
        lines.append(f"| {timestamp} | `{stage}` | { {'start': '启动', '0': '完成'}.get(status, '退出码 ' + status)} | [{Path(path).name}]({path}) |")
    return "\n".join(lines + ["", END_REPORT])


def publish(final, contrast, phases):
    results = render(final, contrast, phases)
    with (OPS / "monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        text = DOC.read_text()
        if BEGIN_REPORT in text:
            prefix, tail = text.split(BEGIN_REPORT, 1)
            _, suffix = tail.split(END_REPORT, 1)
            text = prefix + results + suffix
        else:
            text = text.rstrip() + "\n\n" + results + "\n"
        current = (f"{START}\n**{phases[-1][0].replace('T',' ')[:-6]}（北京时间）｜三组训练、联合冻结及测试已完成。** "
                   f"结果校验通过，见下方最终结果。\n{END}")
        prefix, tail = text.split(START, 1)
        _, suffix = tail.split(END, 1)
        if os.environ.get("STATE_REPORT_DRY_RUN") == "1":
            print(prefix + current + suffix)
            return
        temporary = OPS / f"report-{os.getpid()}.md"
        temporary.write_text(prefix + current + suffix)
        temporary.replace(DOC)


if __name__ == "__main__":
    publish(*collect())
