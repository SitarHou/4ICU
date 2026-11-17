import torch
import torch.nn as nn
import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List
import time
from datetime import datetime
import numpy as np
from collections import defaultdict
import os

training_config = {
        'optimizer': {
            'lr': 3e-4,
            'weight_decay': 0.01,
            'betas': (0.9, 0.999),
        },
        'scheduler': {
            'mode': 'min',
            'patience': 5,
            'factor': 0.5,
            'min_lr': 1e-6,
        },
        'training': {
            'num_epochs': 50,
            'grad_clip': 1.0,
            'log_interval': 20,
            'val_interval': 1,
            'save_interval': 5,
            'early_stopping_patience': 10,
            'monitor_metric': 'val_loss',
        }
}


class TrainingMonitor:

    def __init__(
            self,
            log_dir: str,
            experiment_name: str = None,
    ):
        """
        Args:
            log_dir: 日志目录
            experiment_name: 实验名称（None则自动生成）
        """
        self.log_dir = Path(log_dir)

        if experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_name = f"exp_{timestamp}"

        self.experiment_name = experiment_name
        self.exp_dir = self.log_dir / experiment_name
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        # metrics history
        self.history = defaultdict(list)
        self.epoch_times = []
        self.start_time = time.time()

        # best metricsa
        self.best_metrics = {}

        print(f"experiment root: {self.exp_dir}")

    def log_metrics(
            self,
            metrics: Dict[str, float],
            step: int,
            prefix: str = 'train',
            print_to_console: bool = True
    ):
        """
        记录指标

        Args:
            metrics: 指标字典
            step: 当前步数（epoch或iteration）
            prefix: 前缀（train/val/test）
            print_to_console: 是否打印到终端
        """

        # 打印到终端
        if print_to_console:
            metrics_str = ", ".join([f"{k}={v:.4f}" for k, v in metrics.items()])
            print(f"[{prefix.upper()} Step {step}] {metrics_str}")

    def log_epoch(
            self,
            epoch: int,
            train_metrics: Dict,
            val_metrics: Optional[Dict] = None,
    ):
        """记录epoch级别的信息"""
        epoch_time = time.time() - self.start_time
        self.epoch_times.append(epoch_time)

        print(f"\n{'=' * 80}")
        print(f"Epoch {epoch} summaration | time: {epoch_time:.2f}s")
        print(f"{'=' * 80}")

        # 训练指标
        print(f"Training metrics:")
        for key, value in train_metrics.items():
            print(f"  {key}: {value:.6f}")

        # 验证指标
        if val_metrics:
            print(f"\n Val metrics:")
            for key, value in val_metrics.items():
                print(f"  {key}: {value:.6f}")

                best_key = f'best_val_{key}'
                if best_key not in self.best_metrics or value > self.best_metrics[best_key]:
                    self.best_metrics[best_key] = value
                    print(f" The best metrics {key}: {value:.6f}")


        print(f"{'=' * 80}\n")

    def save_history(self):
        """保存训练历史"""
        history_path = self.exp_dir / 'history.json'
        with open(history_path, 'w') as f:
            # 转换为可序列化格式
            serializable_history = {
                k: [(int(step), float(val)) for step, val in v]
                for k, v in self.history.items()
            }
            json.dump(serializable_history, f, indent=2)
        print(f"Training histroy been saved in : {history_path}")

    def close(self):
        """关闭监控器"""
        self.save_history()
        print(f"监控器已关闭")


class CheckpointManager:
    """Checkpoint保存和加载管理"""

    def __init__(
            self,
            checkpoint_dir: str,
            max_keep: int = 5,
            monitor_metric: str = 'val_f1',
            mode: str = 'max'
    ):
        """
        Args:
            checkpoint_dir: checkpoint保存目录
            max_keep: 最多保留的checkpoint数量
            monitor_metric: 监控指标
            mode: 'max' 或 'min'
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_keep = max_keep
        self.monitor_metric = monitor_metric
        self.mode = mode

        self.best_value = float('-inf') if mode == 'max' else float('inf')
        self.checkpoints = []  # List[(epoch, metric_value, path)]

    def save_checkpoint(
            self,
            epoch: int,
            model: nn.Module,
            optimizer: torch.optim.Optimizer,
            scheduler: Optional[Any] = None,
            metrics: Dict[str, float] = None,
            config: Dict = None,
            is_best: bool = False
    ):
        """保存checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics or {},
            'config': config or {},
        }

        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()

        # 保存常规checkpoint
        ckpt_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pt'
        torch.save(checkpoint, ckpt_path)

        # 记录
        metric_value = metrics.get(self.monitor_metric, 0.0) if metrics else 0.0
        self.checkpoints.append((epoch, metric_value, ckpt_path))

        print(f"Save Checkpoint: {ckpt_path}")

        # 保存最佳模型
        is_new_best = False
        if self.mode == 'max' and metric_value > self.best_value:
            is_new_best = True
        elif self.mode == 'min' and metric_value < self.best_value:
            is_new_best = True

        if is_new_best or is_best:
            self.best_value = metric_value
            best_path = self.checkpoint_dir / 'best_model.pt'
            torch.save(checkpoint, best_path)
            print(f"The best model has been saved in: {best_path} ({self.monitor_metric}={metric_value:.4f})")

        # 清理旧checkpoint
        self._cleanup_old_checkpoints()

    def _cleanup_old_checkpoints(self):
        """清理旧的checkpoint，只保留最近的max_keep个"""
        if len(self.checkpoints) > self.max_keep:
            # 按epoch排序
            self.checkpoints.sort(key=lambda x: x[0])

            # 删除最旧的
            to_delete = self.checkpoints[:-self.max_keep]
            for epoch, _, path in to_delete:
                if path.exists():
                    path.unlink()
                    print(f"Delete checkpoint: {path}")

            self.checkpoints = self.checkpoints[-self.max_keep:]

    def load_checkpoint(
            self,
            model: nn.Module,
            optimizer: Optional[torch.optim.Optimizer] = None,
            scheduler: Optional[Any] = None,
            checkpoint_path: Optional[str] = None,
            load_best: bool = False
    ) -> Dict:
        """
        加载checkpoint

        Args:
            model: 模型
            optimizer: 优化器（可选）
            scheduler: 学习率调度器（可选）
            checkpoint_path: checkpoint路径（None则加载最新）
            load_best: 是否加载最佳模型

        Returns:
            checkpoint内容
        """
        if load_best:
            checkpoint_path = self.checkpoint_dir / 'best_model.pt'
        elif checkpoint_path is None:
            # 找最新的checkpoint
            checkpoints = sorted(self.checkpoint_dir.glob('checkpoint_epoch_*.pt'))
            if not checkpoints:
                raise FileNotFoundError("Cannot find checkpoint")
            checkpoint_path = checkpoints[-1]

        print(f"Load checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # 加载模型
        model.load_state_dict(checkpoint['model_state_dict'])

        # 加载优化器
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # 加载调度器
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        epoch = checkpoint['epoch']
        metrics = checkpoint.get('metrics', {})

        if metrics:
            print(f"  指标: {metrics}")

        return checkpoint

    def get_latest_checkpoint(self) -> Optional[Path]:
        """获取最新checkpoint路径"""
        checkpoints = sorted(self.checkpoint_dir.glob('checkpoint_epoch_*.pt'))
        return checkpoints[-1] if checkpoints else None

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def get_tasks_for_dataset(dataset):
    cfg = load_yaml(r"D:\MoE\project1\configs\datasets.yaml")
    return cfg[dataset]   # dict: {task: weight}

def build_exp_name(base, dataset, task, weight, ratio):
    return f"{base}_{dataset}_{task}_w{weight}_r{int(ratio*100)}"

