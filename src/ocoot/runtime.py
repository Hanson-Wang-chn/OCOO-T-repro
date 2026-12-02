"""Deterministic run state, atomic checkpointing and append-only progress log."""
import datetime as dt
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import sys
import fcntl
import hashlib
import numpy as np
import torch


# 根据 worker 数生成单进程或 torchrun 分布式启动参数。
def gpu_command(arguments, workers):
    launcher = [] if workers == 1 else ['-m', 'torch.distributed.run', '--standalone',
                                        f'--nproc-per-node={workers}']
    return [sys.executable, *launcher, *arguments]


@contextmanager
# 使用非阻塞文件锁保证同一运行目录不会被两个进程同时占用。
def exclusive_run(directory,kind):
    """A process crash releases the OS lock; PID files alone cannot do this."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with open(directory/f'{kind}.lock','a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            lock.seek(0);owner=lock.read().strip()
            raise RuntimeError(f'{kind} is already running in {directory} ({owner})') from None
        lock.seek(0);lock.truncate();lock.write(f'pid={os.getpid()}');lock.flush()
        try:yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)


def timestamp():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds')


# 固定 Python、NumPy、PyTorch 和所有 CUDA 设备的随机种子。
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# 分块计算文件 SHA256，用于校验配置、脚本或后处理证据是否被改动。
def file_sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(16<<20),b''):h.update(block)
    return h.hexdigest()


# 汇总跨框架随机状态，使训练可精确恢复。
def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}


# 将保存的跨框架随机状态恢复到相应生成器。
def restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch']); torch.cuda.set_rng_state_all(s['cuda'])


# 先写入临时文件并刷盘，再原子替换目标，降低 checkpoint 截断风险。
def atomic_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        torch.save(obj, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


# 给结构化事件补充时间戳，并追加到 JSON Lines 日志。
def log_event(path, event):
    event = {'time': timestamp(), **event}
    with open(path, 'a') as f: f.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)


def log_note(directory, message):
    """Append a human-readable milestone beside the run artifacts."""
    with (Path(directory) / 'progress.md').open('a', encoding='utf-8') as history:
        history.write(f'- {timestamp()} {message}\n')


# 双指数滑动平均：维护两套相互独立的模型参数副本。
class DualEMA:
    def __init__(self, model, decays=(0.9999, 0.9996)):
        self.decays = decays
        self.weights = [{n: p.detach().clone() for n, p in model.named_parameters()} for _ in decays]

    @torch.no_grad()
# 对每个 EMA 衰减率执行原地线性插值更新。
    def update(self, model):
        params = dict(model.named_parameters())
        for decay, weights in zip(self.decays, self.weights):
            torch._foreach_lerp_(list(weights.values()), [params[n] for n in weights], 1 - decay)

# 将两套 EMA 权重以衰减率为键导出到 CPU。
    def state_dict(self):
        return {str(d): {n: p.cpu() for n, p in w.items()} for d, w in zip(self.decays, self.weights)}

# 根据保存的衰减率恢复模型权重副本。
    def load_state_dict(self, states, device):
        self.weights = [{n: p.to(device) for n, p in states[str(d)].items()} for d in self.decays]

    @torch.no_grad()
# 把指定 EMA 方案的权重复制回目标模型，用于评估或保存。
    def copy_to(self, model, index=1):
        for n, p in model.named_parameters(): p.copy_(self.weights[index][n])

