import torch
from pathlib import Path
import json
import os
import random
import numpy as np
from datetime import datetime

def safe_nanmin(x: torch.Tensor, dim=1, keepdim=True):
    mask = torch.isnan(x)
    if mask.any():
        x = x.clone()
        x[mask] = torch.inf
    values, _ = torch.min(x, dim=dim, keepdim=keepdim)
    return values

def safe_nanmax(x: torch.Tensor, dim=1, keepdim=True):
    mask = torch.isnan(x)
    if mask.any():
        x = x.clone()
        x[mask] = -torch.inf
    values, _ = torch.max(x, dim=dim, keepdim=keepdim)
    return values

def enforce_unique_monotonic(times: torch.Tensor, eps: float = 1e-4):
    """
    Ensure strictly increasing timestamps without destroying structure.
    Only fix ties or backwards by adding eps.
    """
    out = times.clone()
    B, L = out.shape

    for b in range(B):
        for i in range(1, L):
            if out[b, i] <= out[b, i - 1]:
                out[b, i] = out[b, i - 1] + eps
    return out

def enforce_unique_monotonic_cumsum(times: torch.Tensor, eps: float = 1e-4):
    """
    保证严格递增：x[i] > x[i-1]
    """
    out = times.clone()

    # 构造一个“最小允许值序列”
    # base[i] = out[0] + i * eps
    B, L = out.shape
    base = out[:, :1] + torch.arange(L, device=out.device) * eps

    # 确保 out >= base
    out = torch.maximum(out, base)

    # 再做一次 cumulative max，保证单调
    out = torch.cummax(out, dim=1).values

    return out

def snap_values(t: torch.Tensor, snap: str = "decimal", snap_step: float = 0.1):
    """
    Snap values to a grid:
      snap = "integer" → round to nearest integer
      snap = "decimal" → round to nearest k * snap_step
      snap = None      → no snapping
    """
    if snap is None:
        return t

    if snap == "integer":
        return torch.round(t)

    if snap == "decimal":
        return torch.round(t / snap_step) * snap_step

    raise ValueError(f"Unknown snapping mode: {snap}")

def normalize_time_for_ctrope(
    time_values: torch.Tensor,
    attention_mask: torch.Tensor = None,
    seq_length: int = None,
    alpha: float = 1.0,
    snap: str = "decimal",    # "integer", "decimal", or None
    snap_step: float = 0.1    # Only used when snap="decimal"
):
    """
    Normalize raw time_values → CT-RoPE scale, then apply snapping, then enforce monotonicity.
    """

    time_values = time_values.to(torch.float32)

    if attention_mask is not None:
        masked_time = time_values.masked_fill(attention_mask == 0, float("nan"))
    else:
        masked_time = time_values

    t_min = torch.tensor(0.0, dtype=torch.float32, device=time_values.device)
    t_max = torch.tensor(1440, dtype=torch.float32, device=time_values.device)
    denom = (t_max - t_min).clamp(min=1e-8)

    t_norm = (time_values - t_min) / denom

    max_range = alpha * float(seq_length - 1)
    t_scaled = t_norm * max_range

    t_scaled = torch.nan_to_num(t_scaled, nan=0.0)


    # Snapping
    t_snapped = snap_values(t_scaled, snap=snap, snap_step=snap_step)

    t_fixed = enforce_unique_monotonic_cumsum(t_snapped)
    return t_fixed, t_min, t_max


def save_pretrain_checkpoint(
    model,
    optimizer,
    scheduler,
    config,
    epoch,
    save_dir,
    is_best=False
):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    tag = "best" if is_best else f"epoch_{epoch}"
    ckpt_dir = save_dir / tag
    ckpt_dir.mkdir(exist_ok=True)

    torch.save(model.encoder.state_dict(), ckpt_dir / "encoder.pt")

    if optimizer is not None:
        torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")

    if scheduler is not None:
        torch.save(scheduler.state_dict(), ckpt_dir / "scheduler.pt")

    with open(ckpt_dir / "config.json", "w") as f:
        json.dump(config.__dict__, f, indent=2)

def set_seed(
    seed: int,
    deterministic: bool = True,
    benchmark: bool = False,
):
    """
    设置所有可能的随机种子，保证实验可复现

    Args:
        seed (int): 随机种子
        deterministic (bool): 是否使用确定性算法（True 更可复现，False 更快）
        benchmark (bool): 是否启用 cudnn benchmark（True 更快，但不稳定）
    """


    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = benchmark

    os.environ["PYTHONHASHSEED"] = str(seed)


def create_experiment(base_dir, name=None):
    """
    base_dir: 上级目录（如 /data/project）
    name: experiment 名称，如 exp_001
    """

    if name is None:
        name = datetime.now().strftime("exp_%Y%m%d_%H%M%S")

    # experiments 目录
    exp_root = os.path.join(base_dir, "experiments")
    os.makedirs(exp_root, exist_ok=True)

    # 当前 experiment 目录
    exp_dir = os.path.join(exp_root, name)
    os.makedirs(exp_dir, exist_ok=True)

    # 子目录
    subdirs = ["checkpoints", "plots"]
    for s in subdirs:
        os.makedirs(os.path.join(exp_dir, s), exist_ok=True)

    return exp_dir