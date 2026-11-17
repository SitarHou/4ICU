import copy
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_fscore_support, roc_auc_score
from tqdm import tqdm

from datasets.dataset import Creat_View
from models.finetune_model import MetricsCalculator
from models.model_loss import MoERegularization

from .config import AblationConfig
from .model import AblationPretrainModel


class AblationFineTunedModel(nn.Module):
    def __init__(self, encoder: nn.Module, config: AblationConfig):
        super().__init__()
        self.encoder = encoder
        self.hidden_size = config.hidden_size

        self.attn_fc = nn.Linear(self.hidden_size, 1, bias=False)
        self.binary_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.BatchNorm1d(self.hidden_size // 2),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_size // 2, 1),
        )
        self.interp_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_size // 2),
            nn.Linear(self.hidden_size // 2, 1),
        )
        self.multi_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_size // 2),
            nn.Linear(self.hidden_size // 2, 25),
        )

    def forward(self, values, times, ids, masks, field_mask, s_values, task):
        del s_values
        hidden_states, _, expert_logits = self.encoder(values, times, ids, masks, field_mask)

        scores = self.attn_fc(hidden_states).squeeze(-1)
        masks = masks.clone()
        masks[:, -1] = 0
        scores = scores.masked_fill(masks == 0, -1e9)
        alpha = F.softmax(scores, dim=-1)
        h_pool = torch.sum(alpha.unsqueeze(-1) * hidden_states, dim=1)

        if task == "phenotype":
            return self.multi_head(h_pool), expert_logits
        if task == "imputation":
            return self.interp_head(hidden_states), expert_logits
        return self.binary_head(h_pool), expert_logits


class AblationFineTuner:
    def __init__(self, pretrained_model, task, config: AblationConfig, device: str = "cuda"):
        self.config = config
        self.pretrained_model = pretrained_model
        self.device = torch.device(device)
        self.pretrained_model.to(self.device)
        self.view = Creat_View()
        self.task = task
        self.metric = MetricsCalculator()

    def build_finetune_model(self):
        return AblationFineTunedModel(self.pretrained_model.event_layer, self.config).to(self.device)

    def fine_tune(
        self,
        train_loader,
        val_loader,
        pos_weight=3,
        freeze_encoder: Optional[bool] = None,
        save_path: str = "model.pt",
        log_path: str = "finetune.txt",
        epochs: Optional[int] = None,
    ):
        model = self.build_finetune_model()

        if freeze_encoder is None:
            freeze_encoder = self.config.freeze_encoder
        if epochs is None:
            epochs = self.config.finetune_epochs

        moe_train = self.config.finetune_train_moe
        if freeze_encoder:
            for param in model.encoder.parameters():
                param.requires_grad = False
            if moe_train:
                for name, param in model.named_parameters():
                    should_unfreeze = "gate" in name or "router" in name
                    if self.config.use_dense_ffn and "ffn_layer" in name:
                        should_unfreeze = True
                    if should_unfreeze:
                        param.requires_grad = True

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.finetune_lr,
            weight_decay=self.config.finetune_weight_decay,
        )

        pos_weight = torch.as_tensor(pos_weight, dtype=torch.float32, device=self.device)
        pred_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        interp_fn = nn.MSELoss()

        best_val_score = -float("inf")
        best_model_state = None
        patience_counter = 0

        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        log_file = Path(log_path)
        log_file.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            binary_loss = 0.0
            mse_loss = 0.0
            all_probs, all_preds, all_targets = [], [], []

            for batch_data in tqdm(train_loader, desc=f"Fine-tuning Epoch {epoch + 1}"):
                optimizer.zero_grad()

                if self.task != "imputation":
                    values, times, ids, masks, s_values, y = self._prepare_batch(batch_data, self.task)
                    values, times, ids, masks, field_mask = self.view.add_eos(values, times, ids, masks)
                    task_logits, expert_logits = model(values, times, ids, masks, field_mask, s_values, self.task)
                    if self.task != "phenotype":
                        task_logits = task_logits.squeeze(-1)
                    loss_binary = pred_fn(task_logits, y)
                    loss = loss_binary
                    binary_loss += loss_binary.item()
                else:
                    values, times, ids, masks, s_values, _ = self._prepare_batch(batch_data, "mort_hosp")
                    train_values, times, ids, masks, field_mask = self.view.build_mask_view_4test(values, times, ids, masks)
                    interp_pred, expert_logits = model(train_values, times, ids, masks, field_mask, s_values, self.task)
                    field_mask = field_mask.bool()
                    interp_pred = interp_pred[:, :, 0][field_mask]
                    values = values[:, :, 0][field_mask[:, :-1]]
                    loss_mse = interp_fn(interp_pred, values)
                    loss = loss_mse
                    mse_loss += loss_mse.item()

                if moe_train:
                    loss = self._apply_moe_losses(loss, expert_logits)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()

                if self.task != "imputation":
                    probs = torch.sigmoid(task_logits)
                    preds = (probs > 0.5).long()
                    all_probs.append(probs.detach().cpu().numpy())
                    all_preds.extend(preds.detach().cpu().numpy())
                    all_targets.extend(y.detach().cpu().numpy())

            if self.task != "imputation" and all_probs:
                all_probs_np = np.concatenate(all_probs, axis=0)
                all_preds_np = np.array(all_preds)
                all_targets_np = np.array(all_targets)
                if self.task == "phenotype":
                    result = self.metric.compute_metrics(all_targets_np, all_preds_np, all_probs_np, 25, "macro")
                else:
                    result = self.metric.compute_metrics(all_targets_np, all_preds_np, all_probs_np, 2, "binary")
                self.metric.print_metrics(result)

            model.eval()
            if self.task != "imputation":
                val_loss, val_auroc, val_aupr = self.evaluate_classification(model, val_loader)
            else:
                val_loss = self.evaluate_classification(model, val_loader)
                val_auroc, val_aupr = 0.0, 0.0

            log_str = (
                f"Epoch {epoch + 1}: "
                f"Train Loss={train_loss / len(train_loader):.4f}, "
                f"Classification Loss={binary_loss / len(train_loader):.4f}, "
                f"Mse Loss={mse_loss / len(train_loader):.4f}, "
                f"Val Loss={val_loss:.4f}, "
                f"Val AUPRC={val_aupr:.4f}, "
                f"Val AUROC={val_auroc:.4f}"
            )
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(log_str + "\n")
            print(log_str)

            current_score = -val_loss if self.task == "imputation" else val_auroc
            if current_score > best_val_score:
                best_val_score = current_score
                best_model_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "loss": train_loss / len(train_loader),
                        "config": self.config.to_dict(),
                        "task": self.task,
                    },
                    save_dir / "best_model.pt",
                )
            else:
                patience_counter += 1
                if patience_counter >= self.config.finetune_patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": train_loss / len(train_loader),
                    "config": self.config.to_dict(),
                    "task": self.task,
                },
                save_dir / f"epoch_{epoch + 1}.pt",
            )

        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        print(f"Fine-tuning finished, best score: {best_val_score:.4f}")
        return model, best_val_score

    def evaluate(self, model, dataloader, split: str = "eval", return_predictions: bool = False):
        model.eval()
        pred_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0, device=self.device))
        interp_fn = nn.MSELoss()
        total_loss = 0.0
        all_probs, all_preds, all_targets, all_patient_ids = [], [], [], []

        with torch.no_grad():
            for batch_data in dataloader:
                all_patient_ids.extend(batch_data.get("patient_id", []))
                if self.task != "imputation":
                    values, times, ids, masks, s_values, y = self._prepare_batch(batch_data, self.task)
                    values, times, ids, masks, field_mask = self.view.add_eos(values, times, ids, masks)
                    task_logits, _ = model(values, times, ids, masks, field_mask, s_values, self.task)
                    if self.task != "phenotype":
                        task_logits = task_logits.squeeze(-1)
                    total_loss += pred_fn(task_logits, y).item()

                    probs = torch.sigmoid(task_logits)
                    preds = (probs > 0.5).long()
                    all_probs.append(probs.detach().cpu().numpy())
                    all_preds.append(preds.detach().cpu().numpy())
                    all_targets.append(y.detach().cpu().numpy())
                else:
                    values, times, ids, masks, s_values, _ = self._prepare_batch(batch_data, "mort_hosp")
                    train_values, times, ids, masks, field_mask = self.view.build_mask_view_4test(values, times, ids, masks)
                    interp_pred, _ = model(train_values, times, ids, masks, field_mask, s_values, self.task)
                    field_mask = field_mask.bool()
                    interp_pred = interp_pred[:, :, 0][field_mask]
                    values = values[:, :, 0][field_mask[:, :-1]]
                    total_loss += interp_fn(interp_pred, values).item()

        metrics = {"loss": total_loss / len(dataloader)}
        if self.task == "imputation":
            print(f"\n{split} loss: {metrics['loss']:.4f}")
            return metrics

        all_probs_np = np.concatenate(all_probs, axis=0)
        all_preds_np = np.concatenate(all_preds, axis=0)
        all_targets_np = np.concatenate(all_targets, axis=0)

        if self.task == "phenotype":
            metrics.update(self._compute_phenotype_metrics(all_targets_np, all_preds_np, all_probs_np))
            monitor_auroc = metrics.get("auroc_macro", 0.0)
            monitor_auprc = metrics.get("auprc_macro", 0.0)
        else:
            result = self.metric.compute_metrics(all_targets_np, all_preds_np, all_probs_np, 2, "binary")
            metrics.update(result)
            monitor_auroc = metrics.get("auroc", 0.0)
            monitor_auprc = metrics.get("auprc", 0.0)

        self.metric.print_metrics(metrics, title=f"{split} Metrics")

        if return_predictions:
            metrics["predictions"] = {
                "patient_ids": all_patient_ids,
                "targets": all_targets_np.tolist(),
                "preds": all_preds_np.tolist(),
                "probs": all_probs_np.tolist(),
            }

        metrics["_monitor_auroc"] = monitor_auroc
        metrics["_monitor_auprc"] = monitor_auprc
        return metrics

    def evaluate_classification(self, model, dataloader):
        metrics = self.evaluate(model, dataloader, split="eval", return_predictions=False)
        if self.task == "imputation":
            return metrics["loss"]
        return metrics["loss"], metrics["_monitor_auroc"], metrics["_monitor_auprc"]

    def load_finetuned_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        model = self.build_finetune_model()
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        return model, checkpoint

    def _compute_phenotype_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_probs: np.ndarray):
        metrics = {}
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        metrics["precision"] = precision
        metrics["recall"] = recall
        metrics["f1"] = f1
        try:
            metrics["auroc_macro"] = roc_auc_score(y_true, y_probs, average="macro")
            metrics["auroc_weighted"] = roc_auc_score(y_true, y_probs, average="weighted")
            metrics["auprc_macro"] = average_precision_score(y_true, y_probs, average="macro")
            metrics["auprc_weighted"] = average_precision_score(y_true, y_probs, average="weighted")
        except Exception as exc:
            print(f"Warning: failed to compute phenotype AUC metrics: {exc}")
        return metrics

    def _apply_moe_losses(self, loss, expert_logits):
        for expert_logit in expert_logits:
            if expert_logit is None:
                continue
            if self.config.load_balance_weight > 0:
                loss = loss + MoERegularization.load_balance_loss(
                    expert_logit,
                    self.config.num_experts,
                    self.config.load_balance_weight,
                )
            if self.config.importance_weight > 0:
                loss = loss + MoERegularization.importance_loss(
                    expert_logit,
                    self.config.importance_weight,
                )
            if self.config.sparsity_weight > 0 and self.config.top_k > 0:
                loss = loss + MoERegularization.top_k_gating_loss(
                    expert_logit,
                    self.config.top_k,
                    self.config.sparsity_weight,
                )
        return loss

    def _prepare_batch(self, batch_data, task):
        values = batch_data["values"].to(self.device)
        ids = batch_data["ids"].to(self.device)
        times = batch_data["times"].to(self.device)
        masks = batch_data["masks"].to(self.device)
        s_values = batch_data["s_values"].to(self.device)
        labels = batch_data["labels"][task].to(self.device)
        return values, times, ids, masks, s_values, labels


def load_ablation_pretrained_model(checkpoint_path, config: AblationConfig, device="cuda"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = AblationPretrainModel(config)
    model_state_dict = checkpoint["model_state_dict"]
    model_dict = model.state_dict()

    pretrained_dict = {
        key: value for key, value in model_state_dict.items() if key in model_dict and model_dict[key].shape == value.shape
    }
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict, strict=False)
    return model.to(device)
