import re
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import torch

from baseline.irregular_sequence.utils_phy12 import save_experiment_result

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None


ABLATION_RUN_RE = re.compile(
    r"^(?P<dataset>[^_]+)_(?P<resolution>\d+min)_(?P<variant>.+?)_ft_"
    r"(?P<timestamp>\d{8}_\d{6})_(?P<task>.+?)_w(?P<weight>[\d.]+)_r(?P<ratio>\d+)$"
)


def parse_ablation_run_name(run_name: str) -> dict:
    match = ABLATION_RUN_RE.match(run_name)
    if match is None:
        raise ValueError(f"Unrecognized ablation run name: {run_name}")

    meta = match.groupdict()
    meta["ratio"] = int(meta["ratio"])
    meta["weight"] = float(meta["weight"])
    meta["dataset_key"] = f"{meta['dataset']}_{meta['resolution']}"
    return meta


def _normalize_filters(run_name_filters: Optional[Iterable[str]]) -> List[str]:
    if not run_name_filters:
        return []
    return [str(item).strip() for item in run_name_filters if str(item).strip()]


def _should_keep_run(run_name: str, run_name_filters: List[str]) -> bool:
    if not run_name_filters:
        return True
    return all(token in run_name for token in run_name_filters)


def _infer_num_classes(task: str) -> int:
    return 25 if task == "phenotype" else 2


def export_ablation_run(
    run_dir,
    output_root="results_final",
    model_name: Optional[str] = None,
    dataset_name: Optional[str] = None,
    splits: Iterable[str] = ("val", "test", "external"),
    n_boot: int = 100,
):
    run_dir = Path(run_dir)
    meta = parse_ablation_run_name(run_dir.name)

    if model_name is None:
        model_name = f"ablation_{meta['variant']}"
    if dataset_name is None:
        dataset_name = meta["dataset_key"]

    exported_rows = []
    for split in splits:
        prediction_path = run_dir / f"{split}_predictions.pt"
        if not prediction_path.exists():
            continue

        payload = torch.load(prediction_path, map_location="cpu", weights_only=False)
        y_true = np.asarray(payload["targets"])
        y_pred = np.asarray(payload["probs"])

        save_experiment_result(
            base_dir=str(output_root),
            model_name=model_name,
            dataset=dataset_name,
            task=meta["task"],
            ratio=meta["ratio"],
            split=split,
            y_true=y_true,
            y_pred=y_pred,
            num_classes=_infer_num_classes(meta["task"]),
            n_boot=n_boot,
        )

        exported_rows.append(
            {
                "run_name": run_dir.name,
                "model_name": model_name,
                "dataset": dataset_name,
                "task": meta["task"],
                "variant": meta["variant"],
                "ratio": meta["ratio"],
                "split": split,
                "prediction_file": str(prediction_path),
            }
        )

    if pd is not None:
        return pd.DataFrame(exported_rows)
    return exported_rows


def export_ablation_results(
    finetune_root,
    output_root="results_final",
    run_name_filters: Optional[Iterable[str]] = None,
    splits: Iterable[str] = ("val", "test", "external"),
    n_boot: int = 100,
):
    finetune_root = Path(finetune_root)
    run_name_filters = _normalize_filters(run_name_filters)

    all_rows = []
    for run_dir in sorted(finetune_root.iterdir()):
        if not run_dir.is_dir():
            continue
        if not _should_keep_run(run_dir.name, run_name_filters):
            continue
        if not (run_dir / "evaluation_summary.json").exists():
            continue

        result = export_ablation_run(
            run_dir=run_dir,
            output_root=output_root,
            splits=splits,
            n_boot=n_boot,
        )
        if pd is not None:
            all_rows.extend(result.to_dict("records"))
        else:
            all_rows.extend(result)

    if pd is not None:
        return pd.DataFrame(all_rows)
    return all_rows
