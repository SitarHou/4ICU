from models.finetune_model import *
from torch.utils.data import DataLoader
from tqdm import tqdm
import time
from datasets.dataset import *
from models.finetune_model import *

class Trainer:
    def __init__(self, model: nn.Module, train_dataloader, val_dataloader, config: Config, device: str = 'cuda'):
        self.model = model.to(device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader

        self.device = device
        self.config = config
        self.metrics_calculator = MetricsCalculator()

        self.model_optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-3, weight_decay=1e-5
        )

        self.model_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.model_optimizer, T_max=50, eta_min=1e-6
        )

        self.history = {'loss': [], 'lr': []}

    def val(self, dataloader: DataLoader):
        with torch.no_grad():
            all_labels = []
            all_preds = []
            all_probs = []
            total_loss = 0
            num_batches = len(dataloader)
            for batch_data in dataloader:
                values, times, ids, masks, s_values, labels = self._prepare_batch(batch_data)
                embedding, expert_logit, pred_logit = self.model(values, times, ids, masks, s_values)
                labels = labels[:,0]
                labels = labels.unsqueeze(-1)
                loss = nn.BCEWithLogitsLoss()(pred_logit, labels)
                total_loss += loss.item()
                probs = torch.sigmoid(pred_logit)  # (B, 1)
                preds = (probs >= 0.5).long()

                all_labels.append(labels.cpu().numpy())
                all_preds.append(preds.cpu().numpy())
                all_probs.append(probs.cpu().numpy())

            y_true = np.concatenate(all_labels)
            y_pred = np.concatenate(all_preds)
            y_probs = np.concatenate(all_probs)

            metrics = self.metrics_calculator.compute_metrics(
                y_true, y_pred, y_probs, 2, average='binary'
            )
            self.metrics_calculator.print_metrics(metrics)

            return metrics['auroc'], total_loss / num_batches

    def train(self, epochs: int = 50, save_path: str = 'model.pt'):

        self.model.train()
        print(f"Batch [{len(self.train_dataloader)}]")
        best_roc = 0
        patience = 6
        epochs_no_improve = 0

        for epoch in range(epochs):
            total_loss = 0
            num_batches = len(self.train_dataloader)

            pbar = tqdm(
                self.train_dataloader,
                desc=f"Epoch {epoch + 1}",
                leave=True,  # 保留这一行
                dynamic_ncols=True
            )
            all_labels = []
            all_preds = []
            all_probs = []
            for batch_data in pbar:
                # 准备数据
                self.model_optimizer.zero_grad()
                values, times, ids, masks, s_values, labels = self._prepare_batch(batch_data)

                embedding, expert_logit, pred_logit = self.model( values, times, ids, masks, s_values)
                labels = labels[:, 0]
                labels = labels.unsqueeze(-1)
                pos_weight = torch.tensor(5)
                loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
                loss = loss_fn(pred_logit, labels)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.model_optimizer.step()

                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}"
                })

                total_loss +=loss.item()

                probs = torch.sigmoid(pred_logit)  # (B, 1)
                preds = (probs >= 0.5).long()

                all_labels.append(labels.detach().cpu().numpy())
                all_preds.append(preds.detach().cpu().numpy())
                all_probs.append(probs.detach().cpu().numpy())

            y_true = np.concatenate(all_labels)
            y_pred = np.concatenate(all_preds)
            y_probs = np.concatenate(all_probs)

            metrics = self.metrics_calculator.compute_metrics(
                y_true, y_pred, y_probs, 2, average='binary'
            )

            self.metrics_calculator.print_metrics(metrics)

            current_lr = self.model_optimizer.param_groups[0]['lr']

            tqdm.write(
                f"Epoch {epoch + 1}/{epochs} | Loss{total_loss/num_batches:.4f} "
            )

            self.history['loss'].append(total_loss/num_batches)
            self.history['lr'].append(current_lr)

            self.model_scheduler.step()

            val_roc, val_loss = self.val(self.val_dataloader)
            print(f"  Validation Loss: {val_loss:.4f}")
            if val_roc > best_roc:
                best_roc = val_roc
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                print(f"  No improvement for {epochs_no_improve} epoch(s)")
            # 保存检查点
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.model_optimizer.state_dict(),
                'scheduler': self.model_scheduler.state_dict(),
                'loss': total_loss/num_batches,
                'config': self.config
            }, f"{save_path}_epoch{epoch + 1}.pt")

            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch + 1}")
                torch.save(self.model.state_dict(), save_path)
                break

        torch.save(self.model.state_dict(), save_path)
        print(f"预训练完成！模型已保存至 {save_path}")

    def _prepare_batch(self, batch_data) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        values = batch_data['values'].to(self.device)
        ids = batch_data['ids'].to(self.device)
        times = batch_data['times'].to(self.device)
        masks = batch_data['masks'].to(self.device)
        s_values = batch_data['s_values'].to(self.device)
        labels = batch_data['labels'].to(self.device)

        return values, times, ids, masks, s_values, labels
