from models.pretrain_v2 import *
from tqdm import tqdm
from datasets.dataset import *

class ViewProcessor:
    def __init__(self, model: nn.Module, view: Creat_View):
        self.model = model
        self.view = view

    def compute_views(self, batch_data: Tuple) -> Dict:

        values, times, var_ids, masks = batch_data

        values_c0, times_c0, var_ids_c0, masks_c0, fmask_c0 = self.view.add_eos(values, times, var_ids, masks)
        values_c1, times_c1, var_ids_c1, masks_c1, fmask_c1, values_c2, times_c2, var_ids_c2, masks_c2, fmask_c2 = (
            self.view.build_mod3_view(values, times, var_ids, masks))

        values_m, times_m, var_ids_m, masks_m, fmask_m = self.view.build_mask_view_fast(values, times, var_ids, masks)


        values_all = torch.cat([values_c0, values_c1, values_c2, values_m],dim=0)
        times_all = torch.cat([times_c0, times_c1, times_c2, times_m],dim=0)
        var_ids_all = torch.cat([var_ids_c0, var_ids_c1, var_ids_c2, var_ids_m],dim=0)
        masks_all = torch.cat([masks_c0, masks_c1, masks_c2, masks_m],dim=0)
        field_mask_all = torch.cat([fmask_c0, fmask_c1, fmask_c2, fmask_m], dim=0)


        loss_cl, loss_event, loss_value, expert_logit, correct_num = self.model(values_all, times_all, var_ids_all, masks_all, field_mask_all)

        return {
            'loss_cl': loss_cl,
            'loss_event': loss_event,
            'loss_value': loss_value,
            'correct_num': correct_num,
            'expert_logits': expert_logit
        }


class Trainer:
    def __init__(self, model: nn.Module, train_dataloader, val_dataloader, log_file, config: Config, device: str = 'cuda'):
        self.model = model.to(device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device
        self.config = config
        self.log_file = log_file

        self.viewer = Creat_View()
        self.view_processor = ViewProcessor(model, self.viewer)

        self.model_optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )

        self.model_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.model_optimizer, T_max=50, eta_min=1e-6
        )

    def safe_avg(self, total, count):
        return total / count if count > 0 else None

    def pretrain(self, epochs: int = 50, save_path: str = 'pretrain_model.pt'):
        print("=" * 60)
        print("Pretrain")
        print("=" * 60)

        self.model.train()
        print(f"Batch [{len(self.train_dataloader)}]")
        warm_up = 10
        epoch_mse = 5
        for epoch in range(epochs):
            loss_meter = {
                "total": 0.0,
                "contrastive": 0.0,
                "value": 0.0,
                "event": 0.0,
                "moe_load": 0.0,
                "moe_importance": 0.0,
                "moe_sparsity": 0.0,
            }

            loss_count = {
                "moe_load": 0,
                "moe_importance": 0,
                "moe_sparsity": 0,
            }

            total_num = 0
            correct_num = 0
            num_batches = len(self.train_dataloader)

            pbar = tqdm(
                self.train_dataloader,
                desc=f"Epoch {epoch + 1}",
                leave=True,
                dynamic_ncols=True
            )

            for batch_data in pbar:

                self.model_optimizer.zero_grad()
                values, times, ids, masks, _ = self._prepare_batch(batch_data)

                total_num  += values.size(0)
                views = self.view_processor.compute_views((values, times, ids, masks))
                loss_cl = views['loss_cl']
                loss_value = views['loss_value']
                loss_event = views['loss_event']
                total_num += values.size(0)
                correct_num += views['correct_num']

                if epoch >= epoch_mse:
                    loss = loss_cl + loss_value + loss_event
                else:
                    loss = loss_value + loss_event

                loss_meter["total"] += loss.item()
                loss_meter["contrastive"] += loss_cl.item()
                loss_meter["value"] += loss_value.item()
                loss_meter["event"] += loss_event.item()

                if epoch >= warm_up:
                    for expert_logits in views['expert_logits']:
                        lam = min(1.0, (epoch+1 - warm_up) / warm_up)
                        if self.config is not None and expert_logits is not None:
                            if self.config.load_balance_weight > 0:
                                load_balance_loss = MoERegularization.load_balance_loss(
                                    expert_logits,
                                    self.config.num_experts,
                                    self.config.load_balance_weight
                                )

                                loss += lam*load_balance_loss
                                loss_meter["moe_load"] += load_balance_loss.item()
                                loss_count["moe_load"] += 1

                            if self.config.importance_weight > 0:
                                importance_loss = MoERegularization.importance_loss(
                                    expert_logits,
                                    self.config.importance_weight
                                )
                                loss += lam*importance_loss
                                loss_meter["moe_importance"] += importance_loss.item()
                                loss_count["moe_importance"] += 1

                            if self.config.sparsity_weight > 0 and self.config.top_k > 0:
                                sparsity_loss = MoERegularization.top_k_gating_loss(
                                    expert_logits,
                                    self.config.top_k,
                                    self.config.sparsity_weight
                                )
                                loss += lam*sparsity_loss
                                loss_meter["moe_sparsity"] += sparsity_loss.item()
                                loss_count["moe_sparsity"] += 1

                loss.backward()

                self.model_optimizer.step()

                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}"
                })

            avg_losses = {
                "total": loss_meter["total"] / num_batches,
                "contrastive": loss_meter["contrastive"] / num_batches,
                "value": loss_meter["value"] / num_batches,
                "event": loss_meter["event"] / num_batches,
                "moe_load": self.safe_avg(loss_meter["moe_load"], loss_count["moe_load"]),
                "moe_importance": self.safe_avg(loss_meter["moe_importance"], loss_count["moe_importance"]),
                "moe_sparsity": self.safe_avg(loss_meter["moe_sparsity"], loss_count["moe_sparsity"]),
                "acc": correct_num / total_num
            }

            current_lr = self.model_optimizer.param_groups[0]['lr']
            log_items = [
                f"Loss: {avg_losses['total']:.4f}",
                f"LR: {current_lr:.6f}",
                f"acc: {(correct_num / total_num):.4f}",
            ]

            if avg_losses["contrastive"] is not None:
                log_items.append(f"Contrastive: {avg_losses['contrastive']:.4f}")

            if avg_losses["value"] is not None:
                log_items.append(f"value: {avg_losses['value']:.4f}")

            if avg_losses["event"] is not None:
                log_items.append(f"event: {avg_losses['event']:.4f}")

            if avg_losses["moe_load"] is not None:
                log_items.append(f"MoE_load: {avg_losses['moe_load']:.4f}")

            if avg_losses["moe_importance"] is not None:
                log_items.append(f"MoE_important: {avg_losses['moe_importance']:.4f}")

            if avg_losses["moe_sparsity"] is not None:
                log_items.append(f"MoE_sparsity: {avg_losses['moe_sparsity']:.4f}")

            log_str = f"Epoch {epoch + 1}/{epochs} | " + " | ".join(log_items)
            tqdm.write(log_str)
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(log_str + "\n")



            # 学习率调度
            self.model_scheduler.step()

            # 验证
            if (epoch + 1) % 1 == 0:
                val_loss = self._validate_stage()
                print(f" Validation Loss: {val_loss:.4f}")

                # 保存检查点
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.model_optimizer.state_dict(),
                    'scheduler': self.model_scheduler.state_dict(),
                    'loss': avg_losses['total'],
                    'confige': self.config
                }, f"{save_path}_epoch{epoch + 1}.pt")

        # 保存最终模型
        torch.save(self.model.state_dict(), save_path)
        print(f"预训练完成！模型已保存至 {save_path}")

    def _validate_stage(self) -> float:
        self.model.eval()
        total_loss = 0
        moe_load = 0
        moe_imp = 0
        moe_spa = 0
        loss_cl = 0
        loss_value = 0
        loss_event = 0

        total_num = 0
        correct_num = 0
        num_batches = len(self.val_dataloader)

        with torch.no_grad():
            for batch_data in self.val_dataloader:

                values, times, ids, masks, _ = self._prepare_batch(batch_data)

                views = self.view_processor.compute_views((values, times, ids, masks))
                loss_cl += views['loss_cl'].item()
                loss_event += views['loss_event'].item()
                loss_value += views['loss_value'].item()
                total_loss = loss_cl + loss_event + loss_value

                total_num += values.size(0)
                correct_num += views['correct_num']

                for expert_logits in views['expert_logits']:
                    if self.config is not None and expert_logits is not None:
                        if self.config.load_balance_weight > 0:
                            load_balance_loss = MoERegularization.load_balance_loss(
                                expert_logits,
                                self.config.num_experts,
                                1
                            )

                            total_loss += load_balance_loss
                            moe_load += load_balance_loss.item()

                        if self.config.importance_weight > 0:
                            importance_loss = MoERegularization.importance_loss(
                                expert_logits,
                                1
                            )
                            total_loss += importance_loss
                            moe_imp += importance_loss.item()

                        if self.config.sparsity_weight > 0 and self.config.top_k > 0:
                            sparsity_loss = MoERegularization.top_k_gating_loss(
                                expert_logits,
                                self.config.top_k,
                                1
                            )
                            total_loss += sparsity_loss
                            moe_spa  += sparsity_loss.item()


        avg_loss = total_loss / num_batches
        loss_cl = loss_cl / num_batches
        loss_event = loss_event / num_batches
        loss_value = loss_value / num_batches
        moe_load = moe_load / num_batches
        moe_imp = moe_imp / num_batches
        moe_spa = moe_spa / num_batches

        val_log_str = (
            f"Validation | "
            f"Loss: {avg_loss:.4f} | "
            f"Contrastive: {loss_cl:.4f} | "
            f"Event: {loss_event:.4f} | "
            f"Value: {loss_value:.4f} | "
            f"acc: {correct_num / total_num:.4f} | "
            f"MoE_load: {moe_load:.4f} | "
            f"MoE_important: {moe_imp:.4f} | "
            f"MoE_sparsity: {moe_spa:.4f}"
        )

        print(val_log_str)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(val_log_str + "\n")

        return avg_loss

    def _prepare_batch(self, batch_data) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        values = batch_data['values'].to(self.device)
        ids = batch_data['ids'].to(self.device)
        times = batch_data['times'].to(self.device)
        masks = batch_data['masks'].to(self.device)
        s_values = batch_data['s_values'].to(self.device)

        return values, times, ids, masks, s_values


