from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AblationConfig
from .modules import EventEncoder


class AblationPretrainModel(nn.Module):
    def __init__(self, config: AblationConfig):
        super().__init__()
        self.config = config
        self.event_layer = EventEncoder(config)
        self.value_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, 1),
        )
        self.id_head = nn.Linear(config.hidden_size, config.num_var)

    def forward(
        self,
        input_values: torch.FloatTensor,
        time_values: Optional[torch.FloatTensor] = None,
        var_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        field_mask: Optional[torch.LongTensor] = None,
    ):
        bs = int(input_values.size(0) / 4)
        tokens_mask, eos, expert_logits = self.event_layer(
            input_values=input_values[bs:],
            time_values=time_values[bs:],
            var_ids=var_ids[bs:],
            attention_mask=attention_mask[bs:],
            field_mask=field_mask[bs:],
        )

        tokens_mask = tokens_mask[-bs:]
        value_pos = field_mask[-bs:] == 1
        id_pos = field_mask[-bs:] == 2
        value_pred = self.value_head(tokens_mask)
        id_pred = self.id_head(tokens_mask)

        if value_pos.any():
            loss_value = F.mse_loss(value_pred[value_pos], input_values[:bs][value_pos])
        else:
            loss_value = value_pred.sum() * 0.0

        if id_pos.any():
            loss_event = F.cross_entropy(id_pred[id_pos], var_ids[:bs][id_pos].long())
        else:
            loss_event = id_pred.sum() * 0.0

        eos_odd = eos[:bs]
        eos_even = eos[bs : 2 * bs]
        z_odd = F.normalize(eos_odd, dim=-1)
        z_even = F.normalize(eos_even, dim=-1)
        cos_sim = F.cosine_similarity(z_odd.unsqueeze(1), z_even.unsqueeze(0), dim=-1)
        labels = torch.arange(z_odd.size(0), device=cos_sim.device).long()
        loss_cl = nn.CrossEntropyLoss()(cos_sim, labels)
        correct_num = (torch.argmax(cos_sim, dim=1) == labels).sum().detach().cpu().item()
        return loss_cl, loss_event, loss_value, expert_logits, correct_num

