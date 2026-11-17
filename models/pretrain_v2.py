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

        self.value_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, 1)
        )
        self.id_head = nn.Linear(config.hidden_size, config.num_var)

    @torch.no_grad()
    def extract_eos(
            self,
            input_values: torch.FloatTensor = None,
            time_values: Optional[torch.FloatTensor] = None,
            var_ids: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            field_mask: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None):
        _, eos, expert_logit = self.event_layer(
            input_values=input_values,
            time_values=time_values,
            var_ids=var_ids,
            attention_mask=attention_mask,
            field_mask=field_mask,
            use_cache=use_cache
        )
        return eos, expert_logit

    def forward(
            self,
            input_values: torch.FloatTensor = None,
            time_values: Optional[torch.FloatTensor] = None,
            var_ids: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            field_mask: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None):

        bs = int(input_values.size(0)/4)

        tokens_mask, eos, expert_logit = (
            self.event_layer(input_values[bs:], time_values[bs:], var_ids[bs:], attention_mask[bs:], field_mask[bs:], use_cache))
        tokens_mask = tokens_mask[-bs:]
        value_pos = (field_mask[-bs:] == 1)
        id_pos = (field_mask[-bs:] == 2)
        value_pred = self.value_head(tokens_mask)
        id_pred = self.id_head(tokens_mask)
        loss_value = F.mse_loss(value_pred[value_pos], input_values[:bs][value_pos])
        loss_event = F.cross_entropy(id_pred[id_pos] , var_ids[:bs][id_pos].long())
        eos_odd = eos[:bs]
        eos_even = eos[bs:2 * bs]
        z_odd = F.normalize(eos_odd, dim=-1)
        z_even = F.normalize(eos_even, dim=-1)

        cos_fn = nn.CosineSimilarity(dim=-1)
        cos_sim = cos_fn(z_odd.unsqueeze(1), z_even.unsqueeze(0))

        pos = cos_sim.diag()
        neg = cos_sim[~torch.eye(bs, dtype=bool)]

        labels = torch.arange(z_odd.size(0)).long().to(cos_sim.device)

        loss_fct = nn.CrossEntropyLoss()
        loss_cl = loss_fct(cos_sim,labels)

        correct_num = (torch.argmax(cos_sim, 1) == labels).sum().detach().cpu().item()



        return loss_cl, loss_event, loss_value, expert_logit, correct_num

