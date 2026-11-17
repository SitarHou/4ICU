import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

def set_seed(seed: int, deterministic: bool = True, benchmark: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = benchmark


def normalize_time_for_ctrope(
    time_values: torch.Tensor,
    attention_mask: torch.Tensor,
    seq_length: int,
    alpha: float = 1.0,
    snap_step: float = 0.1,
):
    time_values = time_values.to(torch.float32)
    t_min = torch.tensor(0.0, dtype=torch.float32, device=time_values.device)
    t_max = torch.tensor(1440.0, dtype=torch.float32, device=time_values.device)
    denom = (t_max - t_min).clamp(min=1e-8)
    t_norm = (time_values - t_min) / denom
    max_range = alpha * float(seq_length - 1)
    t_scaled = torch.nan_to_num(t_norm * max_range, nan=0.0)
    t_snapped = torch.round(t_scaled / snap_step) * snap_step
    return _enforce_unique_monotonic_cumsum(t_snapped, attention_mask)


def _enforce_unique_monotonic_cumsum(times: torch.Tensor, attention_mask: torch.Tensor, eps: float = 1e-4):
    out = times.clone()
    _, seq_len = out.shape
    base = out[:, :1] + torch.arange(seq_len, device=out.device) * eps
    out = torch.maximum(out, base)
    out = torch.cummax(out, dim=1).values
    return out * attention_mask


def create_run_dir(output_root: str, dataset: str, resolution: str, variant: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_root) / f"{dataset}_{resolution}min_{variant}_{stamp}"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir


def dump_json(data, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def compute_roc(y_true, y_pred, num_classes):
    if num_classes == 2:
        auc = roc_auc_score(y_true, y_pred)
        auprc = average_precision_score(y_true, y_pred)
    else:
        auc = roc_auc_score(y_true, y_pred, average="macro")
        auprc = average_precision_score(y_true, y_pred, average="macro")
    return auc, auprc


def bootstrap_metrics(y_true, y_pred, num_classes, n_boot=100):
    n = len(y_true)
    aucs, auprcs = [], []

    for _ in range(n_boot):
        idx = np.random.choice(n, n, replace=True)

        if num_classes == 2:
            auc = roc_auc_score(y_true[idx], y_pred[idx])
            auprc = average_precision_score(y_true[idx], y_pred[idx])
        else:
            auc = roc_auc_score(y_true[idx], y_pred[idx], average="macro")
            auprc = average_precision_score(y_true[idx], y_pred[idx], average="macro")

        aucs.append(auc)
        auprcs.append(auprc)

    return np.array(aucs), np.array(auprcs)


def get_stats(arr):
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "ci_95_low": float(np.percentile(arr, 2.5)),
        "ci_95_high": float(np.percentile(arr, 97.5)),
    }


def save_experiment_result(
    base_dir,
    model_name,
    dataset,
    task,
    ratio,
    split,
    y_true,
    y_pred,
    num_classes,
    n_boot=100
):
    # ===== 1. 创建目录 =====
    save_dir = os.path.join(base_dir, model_name)
    os.makedirs(save_dir, exist_ok=True)

    # ===== 2. 计算指标 =====
    auroc, auprc = compute_roc(y_true, y_pred, num_classes)

    # ===== 3. bootstrap =====
    aucs, auprcs = bootstrap_metrics(y_true, y_pred, num_classes, n_boot)

    # ===== 4. 构造结果 =====
    result = {
        "meta": {
            "model": model_name,
            "dataset": dataset,
            "task": task,
            "ratio": ratio,
            "split": split,
            "n_bootstrap": n_boot
        },
        "metrics": {
            "AUROC": {
                "point": float(auroc),
                "stats": get_stats(aucs),
                "bootstrap": aucs.tolist()
            },
            "AUPRC": {
                "point": float(auprc),
                "stats": get_stats(auprcs),
                "bootstrap": auprcs.tolist()
            }
        },
        "raw": {
            "y_true": y_true.tolist(),
            "y_pred": y_pred.tolist()
        }
    }

    # ===== 5. 文件命名 =====
    filename = f"{dataset}_{task}_ratio{ratio}_split{split}.json"
    save_path = os.path.join(save_dir, filename)

    # ===== 6. 保存 =====
    with open(save_path, "w") as f:
        json.dump(result, f, indent=4)

    print(f"Saved: {save_path}")
