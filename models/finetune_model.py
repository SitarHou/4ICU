import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import numpy as np
from datasets.dataset import *
from models.pretrain_model import *
from typing import Dict
from tqdm import tqdm
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, average_precision_score,
    confusion_matrix
)
import copy
from .module import *
from configs.configuration import *
from .model_loss import *


class FineTunedModel(nn.Module):
    def __init__(self, encoder, config: Config):
        super().__init__()

        self.encoder = encoder
        self.hidden_size = config.hidden_size

        self.static_encoder = nn.Sequential(
            nn.Linear(config.d_static, self.hidden_size),
            nn.ReLU(),
            nn.BatchNorm1d(self.hidden_size),
            nn.Dropout(0.1)
        )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.BatchNorm1d(self.hidden_size),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU()
        )


        #attention pooling
        self.attn_fc = nn.Linear(self.hidden_size, 1, bias=False)

        self.binary_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.BatchNorm1d(self.hidden_size// 2),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_size // 2, 1)
        )

        self.interp_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_size // 2),
            nn.Linear(self.hidden_size // 2, 1)
        )

        self.multi_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_size // 2),
            nn.Linear(self.hidden_size // 2, 25)
        )


    def forward(self, values, times, ids, masks, field_mask, s_values, task):
        hidden_states, features, expert_logits = self.encoder(values, times, ids, masks, field_mask)  # [B, D]




        scores = self.attn_fc(hidden_states).squeeze(-1)  # [B, T]
        masks[:, -1] = 0
        scores = scores.masked_fill(masks == 0, -1e9)
        alpha = F.softmax(scores, dim=-1)  # [B, T]
        h_pool = torch.sum(alpha.unsqueeze(-1) * hidden_states, dim=1)  # [B, D]

        if task !='imputation' and task!= 'phenotype':
            task_pred = self.binary_head(h_pool)
            return task_pred, expert_logits
        elif task == 'phenotype':
            task_pred = self.multi_head(h_pool)
            return task_pred, expert_logits
        else:
            interp_pred = self.interp_head(hidden_states)
            return interp_pred, expert_logits

class FineTuner:
    def __init__(self, pretrained_model, task, config: Config, device='cuda'):
        super().__init__()

        self.config = config
        self.pretrained_model = pretrained_model
        self.device = torch.device(device)
        self.pretrained_model.to(self.device)
        self.view = Creat_View()

        self.task = task
        self.mertic = MetricsCalculator()

    def fine_tune(self, train_loader, val_loader, pos_weight = 3,
                  freeze_encoder=True, save_path: str = 'model.pt', log_path: str = 'fintune.txt', epochs=50):

        model = FineTunedModel(self.pretrained_model.event_layer, self.config)
        model.to(self.device)

        moe_train = True
        if freeze_encoder:
            for param in model.encoder.parameters():
                param.requires_grad = False
            print("编码器已冻住")

            if moe_train:
                for name, param in model.named_parameters():
                    if 'gate' in name or 'router' in name:
                        param.requires_grad = True
                        print(f"解冻gate参数: {name}")

        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-5)

        pos_weight = torch.tensor(pos_weight).to(self.device)
        pred_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        interp_fn = nn.MSELoss()

        best_val_score = -float('inf')
        patience, patience_counter = 10, 0


        for epoch in range(epochs):
            model.train()
            train_loss = 0
            binary = 0
            mse = 0
            all_probs, all_preds, all_targets = [], [], []

            for batch_data in tqdm(train_loader, desc=f'Fine-tuning Epoch {epoch + 1}'):
                optimizer.zero_grad()

                if self.task !='imputation':
                    values, times, ids, masks, s_values, y = self._prepare_batch(batch_data, self.task)
                    values, times, ids, masks, field_mask = self.view.add_eos(values, times, ids, masks)
                    task_logits, expert_logits = model(values, times, ids, masks, field_mask, s_values, self.task)
                    task_logits = task_logits.squeeze()
                    loss_binary = pred_fn(task_logits, y)
                    loss = loss_binary
                    binary += loss_binary.item()

                else:
                    values, times, ids, masks, s_values, y = self._prepare_batch(batch_data, 'mort_hosp')
                    train_values, times, ids, masks, field_mask = self.view.build_mask_view_4test(values, times, ids, masks)
                    interp_pred, expert_logits = model(train_values, times, ids, masks, field_mask, s_values, self.task)
                    field_mask = field_mask.bool()
                    interp_pred = interp_pred[:,:,0][field_mask]  # [N_masked]
                    values = values[:,:,0][field_mask[:,:-1]]
                    loss_mse = interp_fn(interp_pred, values)
                    loss = loss_mse
                    mse += loss_mse.item()

                if moe_train:
                    for expert_logit in expert_logits:
                        if self.config is not None and expert_logit is not None:
                            if self.config.load_balance_weight > 0:
                                load_balance_loss = MoERegularization.load_balance_loss(
                                    expert_logit,
                                    self.config.num_experts,
                                    self.config.load_balance_weight
                                )

                                loss +=load_balance_loss

                            if self.config.importance_weight > 0:
                                importance_loss = MoERegularization.importance_loss(
                                    expert_logit,
                                    self.config.importance_weight
                                )
                                loss += importance_loss

                            if self.config.sparsity_weight > 0 and self.config.top_k > 0:
                                sparsity_loss = MoERegularization.top_k_gating_loss(
                                    expert_logit,
                                    self.config.top_k,
                                    self.config.sparsity_weight
                                )
                                loss += sparsity_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                train_loss += loss.item()

                if self.task !='imputation':
                    probs = torch.sigmoid(task_logits)
                    preds = (probs > 0.5).long()

                    all_probs.append(probs.cpu().detach().numpy())
                    all_preds.extend(preds.cpu().numpy())
                    all_targets.extend(y.cpu().numpy())

            if self.task != 'imputation':
                all_probs = np.concatenate(all_probs, axis=0)  # [N, num_classes]
                all_preds = np.array(all_preds)
                all_targets = np.array(all_targets)
                if self.task =='phenotype':
                    type = 'macro'
                    num_class = 25
                else:
                    type ='binary'
                    num_class = 2
                result = self.mertic.compute_metrics(all_targets, all_preds, all_probs, num_class,type)
                self.mertic.print_metrics(result)


            model.eval()

            if self.task != 'imputation':
                val_loss, val_auroc, val_aupr = self.evaluate_classification(model, val_loader)
            else:
                val_loss = self.evaluate_classification(model, val_loader)
                val_aupr = 0
                val_auroc = 0

            log_str = (
                f"Epoch {epoch + 1}: "
                f"Train Loss={train_loss / len(train_loader):.4f}, "
                f"Classification Loss={binary / len(train_loader):.4f}, "
                f"Mse Loss={mse / len(train_loader):.4f}, "
                f"Val Loss={val_loss:.4f},"
                f"Val AUPRC={val_aupr:.4f},"
                f"Val AUROC={val_auroc:.4f}"
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(log_str + "\n")

            print(log_str)

            if self.task != 'imputation':
                if  val_auroc> best_val_score:
                    best_val_score = val_auroc
                    best_model_state = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"早停在 epoch {epoch + 1}")
                        break

            ckpt_path = os.path.join(
                save_path,
                f"epoch_{epoch+1}.pt"
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': train_loss / len(train_loader),
                'config': self.config
            }, ckpt_path)

        print(f"微调完成，最佳验证指标: {best_val_score:.4f}")
        return model, best_val_score

    def evaluate_classification(self, model, dataloader):
        model.eval()
        all_probs, all_preds, all_targets = [], [], []

        pos_weight = torch.tensor(1).to(self.device)
        pred_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        interp_fn = nn.MSELoss()

        val_loss = 0
        binary = 0
        mse = 0

        with torch.no_grad():
            for batch_data in dataloader:

                if self.task !='imputation':
                    values, times, ids, masks, s_values, y = self._prepare_batch(batch_data, self.task)
                    values, times, ids, masks, field_mask = self.view.add_eos(values, times, ids, masks)
                    task_logits, expert_logits = model(values, times, ids, masks, field_mask, s_values, self.task)
                    task_logits = task_logits.squeeze()
                    loss_binary = pred_fn(task_logits, y)
                    val_loss += loss_binary.item()

                    probs = torch.sigmoid(task_logits)
                    preds = (probs > 0.5).long()

                    all_probs.append(probs.cpu().detach().numpy())
                    all_preds.extend(preds.cpu().numpy())
                    all_targets.extend(y.cpu().numpy())

                else:
                    values, times, ids, masks, s_values, y = self._prepare_batch(batch_data, 'mort_hosp')
                    train_values, times, ids, masks, field_mask = self.view.build_mask_view_4test(values, times, ids, masks)
                    interp_pred, expert_logits = model(train_values, times, ids, masks, field_mask, s_values, self.task)
                    field_mask = field_mask.bool()
                    interp_pred = interp_pred[:,:,0][field_mask]  # [N_masked]
                    values = values[:,:,0][field_mask[:,:-1]]
                    loss_mse = interp_fn(interp_pred, values)
                    val_loss += loss_mse.item()


        val_loss  = val_loss / len(dataloader)

        if self.task != 'imputation':
            all_probs = np.concatenate(all_probs, axis=0)  # [N, num_classes]
            all_preds = np.array(all_preds)
            all_targets = np.array(all_targets)
            if self.task == 'phenotype':
                type = 'macro'
                num_class = 25
                result = self.mertic.compute_metrics(all_targets, all_preds, all_probs, num_class, type)
                self.mertic.print_metrics(result)
                return val_loss, result['auroc_macro'], result['auprc_macro']

            else:
                type = 'binary'
                num_class = 2
                result = self.mertic.compute_metrics(all_targets, all_preds, all_probs, num_class, type)
                self.mertic.print_metrics(result)
                return val_loss, result['auroc'], result['auprc']

        else:
            return val_loss

    def _prepare_batch(self, batch_data, task):

        values = batch_data['values'].to(self.device)
        ids = batch_data['ids'].to(self.device)
        times = batch_data['times'].to(self.device)
        masks = batch_data['masks'].to(self.device)
        s_values = batch_data['s_values'].to(self.device)

        labels = batch_data['labels'][task].to(self.device)

        return values, times, ids, masks, s_values, labels


    def evaluate_for_result(self, model, dataloader):
        model.eval()
        all_probs, all_preds, all_targets = [], [], []

        pos_weight = torch.tensor(1).to(self.device)
        pred_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        interp_fn = nn.MSELoss()

        val_loss = 0
        binary = 0
        mse = 0

        with torch.no_grad():
            for batch_data in dataloader:

                if self.task !='imputation':
                    values, times, ids, masks, s_values, y = self._prepare_batch(batch_data, self.task)
                    values, times, ids, masks, field_mask = self.view.add_eos(values, times, ids, masks)
                    task_logits, expert_logits = model(values, times, ids, masks, field_mask, s_values, self.task)
                    task_logits = task_logits.squeeze()
                    loss_binary = pred_fn(task_logits, y)
                    val_loss += loss_binary.item()

                    probs = torch.sigmoid(task_logits)
                    preds = (probs > 0.5).long()

                    all_probs.append(probs.cpu().detach().numpy())
                    all_preds.extend(preds.cpu().numpy())
                    all_targets.extend(y.cpu().numpy())

                else:
                    values, times, ids, masks, s_values, y = self._prepare_batch(batch_data, 'mort_hosp')
                    train_values, times, ids, masks, field_mask = self.view.build_mask_view_4test(values, times, ids, masks)
                    interp_pred, expert_logits = model(train_values, times, ids, masks, field_mask, s_values, self.task)
                    field_mask = field_mask.bool()
                    interp_pred = interp_pred[:,:,0][field_mask]  # [N_masked]
                    values = values[:,:,0][field_mask[:,:-1]]
                    loss_mse = interp_fn(interp_pred, values)
                    val_loss += loss_mse.item()


        val_loss  = val_loss / len(dataloader)

        if self.task != 'imputation':
            all_probs = np.concatenate(all_probs, axis=0)  # [N, num_classes]
            all_preds = np.array(all_preds)
            all_targets = np.array(all_targets)
            if self.task == 'phenotype':
                type = 'macro'
                num_class = 25
                result = self.mertic.compute_metrics(all_targets, all_preds, all_probs, num_class, type)
                self.mertic.print_metrics(result)
                return val_loss, all_targets, all_probs

            else:
                type = 'binary'
                num_class = 2
                result = self.mertic.compute_metrics(all_targets, all_preds, all_probs, num_class, type)
                self.mertic.print_metrics(result)
                return val_loss, all_targets, all_probs

        else:
            return val_loss

class MetricsCalculator:
    """评估指标计算器"""

    @staticmethod
    def compute_metrics(
            y_true: np.ndarray,
            y_pred: np.ndarray,
            y_probs: Optional[np.ndarray] = None,
            num_classes: int = 2,
            average: str = 'binary'
    ) -> Dict[str, float]:
        """
        计算分类指标

        Args:
            y_true: 真实标签 [N]
            y_pred: 预测标签 [N]
            y_probs: 预测概率 [N, num_classes]
            num_classes: 类别数
            average: 'binary', 'macro', 'weighted'

        Returns:
            指标字典
        """
        metrics = {}

        # 基础指标
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        # Precision, Recall, F1
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=average, zero_division=0
        )
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f1'] = f1

        # 如果有概率输出，计算AUC
        if y_probs is not None:
            try:
                if num_classes == 2:
                    # 二分类
                    metrics['auroc'] = roc_auc_score(y_true, y_probs)
                    metrics['auprc'] = average_precision_score(y_true, y_probs)

                    # 混淆矩阵
                    cm = confusion_matrix(y_true, y_pred)
                    metrics['confusion_matrix'] = cm
                else:
                    # 多分类
                    metrics['auroc_macro'] = roc_auc_score(
                        y_true, y_probs, multi_class='ovr', average='macro'
                    )
                    metrics['auroc_weighted'] = roc_auc_score(
                        y_true, y_probs, multi_class='ovr', average='weighted'
                    )
                    y_true_onehot = label_binarize(y_true, classes=list(range(num_classes)))
                    metrics['auprc_macro'] = average_precision_score(y_true_onehot, y_probs, average='macro')
                    metrics['auprc_weighted'] = average_precision_score(y_true_onehot, y_probs, average='weighted')
            except Exception as e:
                print(f"警告: 计算AUC时出错: {e}")


        # 类别特定指标
        if num_classes > 2:
            precision_per_class, recall_per_class, f1_per_class, _ = \
                precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)

            for i in range(num_classes):
                metrics[f'precision_class_{i}'] = precision_per_class[i]
                metrics[f'recall_class_{i}'] = recall_per_class[i]
                metrics[f'f1_class_{i}'] = f1_per_class[i]

        return metrics

    @staticmethod
    def print_metrics(metrics: Dict[str, float], title: str = "Evaluation Metrics"):
        """打印指标"""
        print(f"\n{'=' * 60}")
        print(f"{title}")
        print(f"{'=' * 60}")

        # 主要指标
        main_metrics = ['accuracy', 'precision', 'recall', 'f1', 'auroc', 'auprc']
        for key in main_metrics:
            if key in metrics:
                print(f"{key:15s}: {metrics[key]:.4f}")

        # 混淆矩阵
        if 'confusion_matrix' in metrics:
            print(f"\n混淆矩阵:")
            print(metrics['confusion_matrix'])

    @staticmethod
    def compute_roc(y_true, y_pred, num_classes):
        if num_classes == 2:
            auc = roc_auc_score(y_true, y_pred)
            auprc = average_precision_score(y_true, y_pred)
        else:
            auc = roc_auc_score(y_true, y_pred, average="macro")
            auprc = average_precision_score(y_true, y_pred, average="macro")
        return auc, auprc


    @staticmethod
    def bootstrap_metrics(y_true, y_pred, num_classes, n_boot=100):
        n = len(y_true)
        aucs, auprcs = [], []

        for i in range(n_boot):
            idx = np.random.choice(n, n, replace=True)

            if num_classes == 2:
                auc = roc_auc_score(y_true[idx], y_pred[idx])
                auprc = average_precision_score(y_true[idx], y_pred[idx])

            elif num_classes != 2:
                auc = roc_auc_score(y_true[idx], y_pred[idx], average="macro")
                auprc = average_precision_score(y_true[idx], y_pred[idx], average="macro")

            aucs.append(auc)
            auprcs.append(auprc)

        return aucs, auprcs

    @staticmethod
    def get_stats(arr):
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "ci_95_low": float(np.percentile(arr, 2.5)),
            "ci_95_high": float(np.percentile(arr, 97.5)),
        }


def load_pretrained_model(checkpoint_path, config=None, device='cuda'):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)


    model = Model(config)

    model_state_dict = checkpoint['model_state_dict']

    model_dict = model.state_dict()

    pretrained_dict = {k: v for k, v in model_state_dict.items()
                       if k in model_dict and model_dict[k].shape == v.shape}

    missing_keys = [k for k in model_dict.keys() if k not in pretrained_dict]
    unexpected_keys = [k for k in model_state_dict.keys() if k not in model_dict]

    if missing_keys:
        print(f"警告: 以下层没有预训练权重，将随机初始化: {missing_keys}")
    if unexpected_keys:
        print(f"警告: checkpoint中有但当前模型没有的层: {unexpected_keys}")


    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict, strict=False)

    return model
