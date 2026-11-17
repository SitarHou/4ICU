from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn
from tqdm import tqdm

from .config import AblationConfig
from .data import Creat_View
from .losses import MoERegularization
from .utils import dump_json


class ViewProcessor:
    def __init__(self, model: nn.Module, view: Creat_View):
        self.model = model
        self.view = view

    def compute_views(self, batch_data: Tuple[torch.Tensor, ...]) -> Dict:
        values, times, var_ids, masks = batch_data
        values_c0, times_c0, var_ids_c0, masks_c0, fmask_c0 = self.view.add_eos(values, times, var_ids, masks)
        values_c1, times_c1, var_ids_c1, masks_c1, fmask_c1, values_c2, times_c2, var_ids_c2, masks_c2, fmask_c2 = (
            self.view.build_mod3_view(values, times, var_ids, masks)
        )
        values_m, times_m, var_ids_m, masks_m, fmask_m = self.view.build_mask_view_fast(values, times, var_ids, masks)

        values_all = torch.cat([values_c0, values_c1, values_c2, values_m], dim=0)
        times_all = torch.cat([times_c0, times_c1, times_c2, times_m], dim=0)
        var_ids_all = torch.cat([var_ids_c0, var_ids_c1, var_ids_c2, var_ids_m], dim=0)
        masks_all = torch.cat([masks_c0, masks_c1, masks_c2, masks_m], dim=0)
        field_mask_all = torch.cat([fmask_c0, fmask_c1, fmask_c2, fmask_m], dim=0)

        loss_cl, loss_event, loss_value, expert_logits, correct_num = self.model(
            values_all, times_all, var_ids_all, masks_all, field_mask_all
        )
        return {
            "loss_cl": loss_cl,
            "loss_event": loss_event,
            "loss_value": loss_value,
            "correct_num": correct_num,
            "expert_logits": expert_logits,
        }


class AblationTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_dataloader,
        val_dataloader,
        config: AblationConfig,
        run_dir: Path,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config
        self.device = device
        self.run_dir = Path(run_dir)
        self.viewer = Creat_View()
        self.view_processor = ViewProcessor(self.model, self.viewer)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config.epochs, eta_min=1e-6)
        self.log_file = self.run_dir / "train.log"
        dump_json(config.to_dict(), self.run_dir / "config.json")

    def train(self) -> None:
        best_val = float("inf")
        for epoch in range(self.config.epochs):
            train_metrics = self._run_epoch(epoch, training=True)
            val_metrics = self._run_epoch(epoch, training=False)
            self.scheduler.step()

            train_line = self._format_metrics("train", epoch, train_metrics)
            val_line = self._format_metrics("val", epoch, val_metrics)
            print(train_line)
            print(val_line)
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(train_line + "\n")
                f.write(val_line + "\n")

            is_best = val_metrics["total"] < best_val
            self._save_checkpoint(epoch + 1, is_best=is_best)
            best_val = min(best_val, val_metrics["total"])

    def _run_epoch(self, epoch: int, training: bool) -> Dict[str, float]:
        dataloader = self.train_dataloader if training else self.val_dataloader
        self.model.train(training)
        totals = {
            "total": 0.0,
            "contrastive": 0.0,
            "value": 0.0,
            "event": 0.0,
            "moe_load": 0.0,
            "moe_importance": 0.0,
            "moe_sparsity": 0.0,
            "acc_num": 0.0,
            "acc_den": 0.0,
        }
        moe_counts = {"moe_load": 0, "moe_importance": 0, "moe_sparsity": 0}
        iterator = tqdm(dataloader, desc=f"{'Train' if training else 'Val'} {epoch + 1}", leave=False, dynamic_ncols=True)

        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch_data in iterator:
                values, times, ids, masks = self._prepare_batch(batch_data)
                views = self.view_processor.compute_views((values, times, ids, masks))
                loss = self._compose_loss(epoch, views, totals, moe_counts)

                if training:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                iterator.set_postfix(loss=f"{loss.item():.4f}")
                totals["acc_num"] += views["correct_num"]
                totals["acc_den"] += values.size(0)

        num_batches = max(1, len(dataloader))
        return {
            "total": totals["total"] / num_batches,
            "contrastive": totals["contrastive"] / num_batches,
            "value": totals["value"] / num_batches,
            "event": totals["event"] / num_batches,
            "moe_load": self._safe_div(totals["moe_load"], moe_counts["moe_load"]),
            "moe_importance": self._safe_div(totals["moe_importance"], moe_counts["moe_importance"]),
            "moe_sparsity": self._safe_div(totals["moe_sparsity"], moe_counts["moe_sparsity"]),
            "acc": self._safe_div(totals["acc_num"], totals["acc_den"]),
        }

    def _compose_loss(self, epoch: int, views: Dict, totals: Dict, moe_counts: Dict):
        loss_cl = views["loss_cl"]
        loss_value = views["loss_value"]
        loss_event = views["loss_event"]

        if self.config.use_value and self.config.use_variable:
            if epoch >= self.config.value_event_only_epochs:
                loss = loss_cl + loss_value + loss_event
            else:
                loss = loss_value + loss_event
        elif not(self.config.use_variable):
            if epoch >= self.config.value_event_only_epochs:
                loss = loss_cl + loss_value
            else:
                loss = loss_value
        elif not(self.config.use_value):
            if epoch >= self.config.value_event_only_epochs:
                loss = loss_cl + loss_event
            else:
                loss = loss_event

        totals["contrastive"] += loss_cl.item()
        totals["value"] += loss_value.item()
        totals["event"] += loss_event.item()

        if self.config.use_moe and epoch >= self.config.warmup_moe_epochs:
            lam = min(1.0, (epoch + 1 - self.config.warmup_moe_epochs) / max(1, self.config.warmup_moe_epochs))
            for expert_logits in views["expert_logits"]:
                if expert_logits is None:
                    continue
                if self.config.load_balance_weight > 0:
                    aux = MoERegularization.load_balance_loss(
                        expert_logits, self.config.num_experts, self.config.load_balance_weight
                    )
                    loss = loss + lam * aux
                    totals["moe_load"] += aux.item()
                    moe_counts["moe_load"] += 1
                if self.config.importance_weight > 0:
                    aux = MoERegularization.importance_loss(expert_logits, self.config.importance_weight)
                    loss = loss + lam * aux
                    totals["moe_importance"] += aux.item()
                    moe_counts["moe_importance"] += 1
                if self.config.sparsity_weight > 0 and self.config.top_k > 0:
                    aux = MoERegularization.top_k_gating_loss(expert_logits, self.config.top_k, self.config.sparsity_weight)
                    loss = loss + lam * aux
                    totals["moe_sparsity"] += aux.item()
                    moe_counts["moe_sparsity"] += 1

        totals["total"] += loss.item()
        return loss

    def _prepare_batch(self, batch_data):
        values = batch_data["values"].to(self.device)
        ids = batch_data["ids"].to(self.device)
        times = batch_data["times"].to(self.device)
        masks = batch_data["masks"].to(self.device)
        return values, times, ids, masks

    def _save_checkpoint(self, epoch: int, is_best: bool) -> None:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "config": self.config.to_dict(),
        }
        epoch_path = self.run_dir / "checkpoints" / f"epoch_{epoch}.pt"
        torch.save(checkpoint, epoch_path)
        if is_best:
            torch.save(checkpoint, self.run_dir / "checkpoints" / "best.pt")

    @staticmethod
    def _safe_div(num: float, den: float):
        return num / den if den else 0.0

    def _format_metrics(self, split: str, epoch: int, metrics: Dict[str, float]) -> str:
        return (
            f"{split.upper()} Epoch {epoch + 1}/{self.config.epochs} | "
            f"loss={metrics['total']:.4f} | cl={metrics['contrastive']:.4f} | "
            f"value={metrics['value']:.4f} | event={metrics['event']:.4f} | "
            f"acc={metrics['acc']:.4f} | moe_load={metrics['moe_load']:.4f} | "
            f"moe_importance={metrics['moe_importance']:.4f} | moe_sparsity={metrics['moe_sparsity']:.4f}"
        )

