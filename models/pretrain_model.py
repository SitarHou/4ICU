from .module import *
from configs.configuration import *
from .model_loss import *

class Model(nn.Module):
    def __init__(self, config: Config):
        super().__init__()

        self.use_static = config.finetune
        self.event_layer = EventEncoder(config)
        self.mlp = nn.Sequential(nn.Linear(config.hidden_size, config.hidden_size), nn.Dropout(config.dropout))
        self.config = config

    def forward(
            self,
            input_values: torch.FloatTensor = None,
            time_values: Optional[torch.FloatTensor] = None,
            var_ids: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            field_mask: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None):

        bs = int(input_values.size(0)/4)
        tokens_origin, tokens_mask, eos, expert_logit = self.event_layer(input_values, time_values, var_ids, attention_mask, field_mask, use_cache)
        eos_origin = eos[:bs, :]
        sigma = torch.rand(bs, 1, device=eos.device)  # σ ~ U(0,1), per sample
        epsilon = torch.randn_like(eos_origin)  # ε ~ N(0,1)
        noise = epsilon * sigma  # n ~ N(0, σ)
        eos_noisy = eos_origin + noise

        eos = torch.cat([eos[:3 * bs],
            eos_noisy
        ], dim=0)
        eos = F.normalize(eos, dim=-1)

        sim_matrix = torch.matmul(eos, eos.T) / self.config.temperature
        total_loss = 0.0
        num_views = 4
        eps = 1e-8

        pos_mask = torch.zeros(bs*num_views, bs*num_views, dtype=torch.bool, device=eos.device)
        for i in range(bs):
            view_indices = [i + j * bs for j in range(num_views)]
            for a in view_indices:
                for b in view_indices:
                    if a != b:  # 排除自己
                        pos_mask[a, b] = True

        pos_mask.fill_diagonal_(False)
        exp_sim = torch.exp(sim_matrix)
        denom = exp_sim.sum(dim=1, keepdim=True) - torch.diag(exp_sim).view(-1, 1)
        num = exp_sim * pos_mask.float()
        losses = -torch.log((num + 1e-8) / (denom + 1e-8)) * pos_mask.float()
        loss_cl = losses.sum() / (bs * num_views * (num_views - 1))


        mask_idx = field_mask[3*bs:4*bs] != 0

        if mask_idx.any():
            pred_tokens = tokens_mask[mask_idx]
            target_tokens = tokens_origin[mask_idx].detach()
            loss_mse = F.mse_loss(pred_tokens, target_tokens)
        else:
            loss_mse = torch.tensor(0.0, device=tokens_mask.device)

        return loss_cl, loss_mse, expert_logit


