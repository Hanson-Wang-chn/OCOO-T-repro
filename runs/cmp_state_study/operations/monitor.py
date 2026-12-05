"""Read-only periodic health snapshots of this study plus the shared Markdown log."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from zoneinfo import ZoneInfo

ROOT = Path.cwd()
RUNS = ROOT / "runs"
STUDY = RUNS / "cmp_state_study"
OPS = STUDY / "operations"
DOC = ROOT / "state-train.md"
GROUPS = {"A": "cmp_state_onehot", "B": "cmp_state_esm2", "D": "cmp_state_onehot_matched"}
TZ = ZoneInfo("Asia/Shanghai")
START = "<!-- state-progress-start -->"
END = "<!-- state-progress-end -->"


def read_json(path):
    if path.is_file():
        return json.loads(path.read_text())
    return None


def read_events(directory):
    path = directory / "events.jsonl"
    if not path.is_file():
        return []
    result = []
    for line in path.read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return result


def phase_rows():
    path = OPS / "phases.tsv"
    if not path.is_file():
        return []
    return [line.split("\t") for line in path.read_text().splitlines() if len(line.split("\t")) == 4]


def gpu_status():
    proc = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                           "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=10)
    return proc.stdout.strip().splitlines() if proc.returncode == 0 else []


def snapshot():
    now = datetime.now(TZ)
    states = {}
    path = OPS / "supervisor.pid"
    pid = int(path.read_text()) if path.is_file() else None
    alive = False
    if pid is not None:
        status = Path(f"/proc/{pid}/stat")
        try:
            alive = status.read_text().rsplit(") ", 1)[1][0] != "Z"
        except FileNotFoundError:
            pass
    for group, location in GROUPS.items():
        directory = RUNS / location
        events = read_events(directory)
        train = [e for e in events if e["stage"] == "train"]
        vals = [e for e in events if e["stage"] == "validation"]
        completed = read_json(directory / "training_complete.json")
        last = directory / "last.pt"
        rates = [x["steps_per_sec"] for x in train[-24:] if x["step"] > 1]
        current = train[-1] if train else None
        states[group] = {
            "step": completed["step"] if completed else (current["step"] if current else 0),
            "latest_train": current, "latest_val": vals[-1] if vals else None, "n_val": len(vals),
            "recent_steps_per_sec": statistics.median(rates) if rates else None,
            "complete": completed, "has_checkpoint": last.is_file(),
            "selection": (directory / "validation/selection.json").is_file(),
            "val_samples": (directory / "validation_samples.json").is_file(),
            "val_floors": [p.name for p in sorted((directory / "validation").glob("floor_*")) if (p / "manifest.json").is_file()],
            "test_samples": (directory / "test_samples.json").is_file(),
            "test_floors": [p.name for p in sorted((directory / "test").glob("floor_*")) if (p / "manifest.json").is_file()],
            "test": (directory / "test/complete.json").is_file(),
        }
    phases = phase_rows()
    return {"time": now.isoformat(timespec="seconds"), "supervisor_alive": alive,
            "phase": phases[-1][1:] if phases else None, "groups": states, "gpu": gpu_status(),
            "frozen": (STUDY / "frozen.json").is_file(), "complete": (STUDY / "complete.json").is_file()}


def hours(seconds):
    minutes = round(seconds / 60)
    return f"{minutes // 60} 小时 {minutes % 60:02} 分" if minutes >= 60 else f"{minutes} 分钟"


def describe(state):
    stage, status, _ = state["phase"] or ("train", "start", "")
    groups = state["groups"]
    active = next((g for g, rec in groups.items() if not rec["complete"]), None)
    if state["complete"] and stage == "test" and status == "0":
        phase = "整组测试已完成，正在复核和汇总结果"
    elif not state["supervisor_alive"] and status != "0":
        phase = f"`{stage}` 阶段退出（状态 {status}），正在检查"
    elif stage == "train":
        phase = f"{active} 组训练" if active else "三组训练完成，正在切换到联合冻结"
    elif stage == "freeze":
        phase = "联合冻结验证选择"
    else:
        phase = "冻结测试与配对汇总"
    parts = []
    for g, rec in groups.items():
        step = rec["step"]
        if rec["complete"]:
            best = rec["complete"]["best"]["step"]
            fit = hours(rec["complete"]["fit_seconds"])
            parts.append(f"{g} 已完成 100,000 步（{fit}，最佳筛选步 {best:,}）")
        elif step:
            parts.append(f"{g} {step:,}/100,000（{step / 1000:.1f}%）")
        else:
            parts.append(f"{g} 待启动")
    latest = groups[active] if active else None
    stats = []
    if stage == "train" and latest and latest["latest_train"]:
        event = latest["latest_train"]
        stats.append(f"最近窗口 energy {event['energy']:.4f}，LR {event['lr']:.3g}，"
                     f"平均梯度范数 {event['grad_norm_mean']:.3f}，裁剪 {event['grad_clip_fraction']:.1%}")
        rate = latest["recent_steps_per_sec"]
        if rate:
            stats.append(f"近 24 个窗口中位吞吐 {rate:.2f} 步/秒。按此吞吐估算该组剩余步数约需 {hours((100000 - latest['step']) / rate)}，全量验证与落盘另计")
        val = latest["latest_val"]
        if val:
            m = val["metrics"]
            stats.append(f"已验证 {latest['n_val']}/50 次，最近第 {val['step']:,} 步，"
                         f"PDCorr {m['PDCorr']:.4f}，MSE {m['MSE']:.5f}，验证能量 {val['val_energy']:.4f}，"
                         f"当前最佳步 {val['best_step']:,}，超界 {val['above_eval_max_count']:,} 项")
        if latest["has_checkpoint"]:
            stats.append("训练断点已落盘")
        age = (datetime.fromisoformat(state["time"]) - datetime.fromisoformat(event["time"])).total_seconds()
        if age >= 600:
            stats.append(f"训练日志 {hours(age)}未更新，检查阶段日志及进程")
    if stage != "train":
        stats.append("验证已冻结 " + "、".join(g for g, r in groups.items() if r["selection"])
                     if any(r["selection"] for r in groups.values()) else "验证冻结进行中")
        if stage == "test":
            progress = [f"{g} {len(r['test_floors'])}/2 个阈值"
                        for g, r in groups.items() if r["test_samples"]]
            if progress:
                stats.append("测试评分 " + "，".join(progress))
    if state["gpu"]:
        fields = [tuple(int(s.strip()) for s in row.split(",")) for row in state["gpu"]]
        stats.append("四卡显存 MiB " + "/".join(str(row[1]) for row in fields)
                     + "，瞬时利用率 " + "/".join(f"{row[2]}%" for row in fields))
    return phase, "，".join(parts), stats


def record(state, note=None):
    phase, parts, stats = describe(state)
    stamp = datetime.fromisoformat(state["time"]).strftime("%m-%d %H:%M:%S")
    current = f"**{stamp}（北京时间）｜{phase}。** {parts}。"
    detail = [part.rstrip("。") for part in stats]
    report = f"- **{stamp}** {phase}。{parts}。"
    with (OPS / "monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        text = DOC.read_text()
        if START not in text:
            before, end = text.split("## 巡检记录\n", 1)
            text = before.split("## 当前状态\n")[0] + f"## 当前状态\n\n{START}\n{END}\n\n## 巡检记录\n" + end
        headline = f"{START}\n{current}\n"
        if detail:
            headline += "\n" + "\n".join(f"- {line}。" for line in detail) + "\n"
        headline += END
        prior, rest = text.split(START, 1)
        _, after = rest.split(END, 1)
        line = report + (" " + "。".join(detail[:4]) + "。" if detail else "")
        if note:
            line += f" {note}"
        body = (prior + headline + after).rstrip() + "\n\n" + line + "\n"
        temporary = OPS / f"monitor-{os.getpid()}.md"
        temporary.write_text(body)
        temporary.replace(DOC)
        with (OPS / "monitor.jsonl").open("a") as stream:
            stream.write(json.dumps(state, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("record", "status", "watch"))
    parser.add_argument("--note")
    parser.add_argument("--interval", type=float, default=600)
    args = parser.parse_args()
    if args.action == "status":
        state = snapshot()
        print(json.dumps(state, ensure_ascii=False))
    elif args.action == "record":
        record(snapshot(), args.note)
    else:
        while True:
            time.sleep(args.interval)
            try:
                state = snapshot()
                if state["complete"] and state["phase"][:2] == ["test", "0"]:
                    break
                record(state)
                if not state["supervisor_alive"]:
                    break
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                with (OPS / "monitor-errors.log").open("a") as stream:
                    print(datetime.now(TZ).isoformat(), repr(exc), file=stream)


if __name__ == "__main__":
    main()
