import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.activations import ACT2FN

from .config import AblationConfig
from .utils import normalize_time_for_ctrope


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class InputEmbedding(nn.Module):
    def __init__(self, config: AblationConfig):
        super().__init__()
        self.config = config
        self.value_embed = nn.Linear(1, config.hidden_size)
        self.var_embed = nn.Embedding(config.num_var + 2, config.hidden_size)
        self.value_mask_embed = nn.Parameter(torch.zeros(config.hidden_size))
        self.var_mask_embed = nn.Parameter(torch.zeros(config.hidden_size))
        self.act_fn = ACT2FN[config.hidden_act]
        nn.init.normal_(self.value_embed.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, var_ids: torch.Tensor, mask_type: torch.Tensor) -> torch.Tensor:
        if self.config.zero_value_input:
            x = torch.zeros_like(x)
        if self.config.zero_var_input:
            var_ids = torch.zeros_like(var_ids)

        value_emb = self.value_embed(x)
        var_emb = self.var_embed(var_ids)

        value_mask = mask_type == 1
        id_mask = mask_type == 2
        normal = mask_type == 0

        emb = torch.zeros_like(value_emb)
        emb[normal] = value_emb[normal] + var_emb[normal]
        emb[value_mask] = self.value_mask_embed.view(1, 1, -1) + var_emb[value_mask]
        emb[id_mask] = value_emb[id_mask] + self.var_mask_embed.view(1, 1, -1)
        return self.act_fn(emb)


class ContinuousTimeRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, time_values: torch.Tensor):
        freqs = torch.einsum("b s, d -> b s d", time_values.to(dtype=torch.float32), self.inv_freq.to(q.device))
        emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)
        cos = emb.cos().to(q.dtype)
        sin = emb.sin().to(q.dtype)
        q_embed = (q * cos) + (rotate_half(q) * sin)
        k_embed = (k * cos) + (rotate_half(k) * sin)
        return q_embed, k_embed


class LearnedTimeEmbedding(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, time_values: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        time_features = self.net(time_values.unsqueeze(-1))
        return time_features * pad_mask.unsqueeze(-1).to(time_features.dtype)


class TemporalBlock(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str, bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class SparseExpertsLayer(nn.Module):
    def __init__(self, config: AblationConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        moe_intermediate_size = config.intermediate_size // self.top_k

        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                TemporalBlock(
                    hidden_size=config.hidden_size,
                    intermediate_size=moe_intermediate_size,
                    hidden_act=config.hidden_act,
                )
                for _ in range(self.num_experts)
            ]
        )
        self.shared_expert = TemporalBlock(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if param.dim() > 1:
                if "gate" in name:
                    nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(self.num_experts))
                else:
                    nn.init.xavier_uniform_(param)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        attention_mask = (attention_mask > -1e4).view(-1)
        valid_hidden = hidden_states[attention_mask]

        router_logits = self.gate(valid_hidden)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(valid_hidden.dtype)

        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)
        valid_indices = attention_mask.nonzero(as_tuple=False).squeeze(1)

        for expert_idx in range(self.num_experts):
            idx, token_idx = torch.where(expert_mask[expert_idx])
            if token_idx.numel() == 0:
                continue
            expert_out = self.experts[expert_idx](valid_hidden[token_idx])
            expert_out = expert_out * routing_weights[token_idx, idx, None]
            final_hidden_states.index_add_(0, valid_indices[token_idx], expert_out)

        shared_expert_output = self.shared_expert(valid_hidden)
        shared_expert_output = torch.sigmoid(self.shared_expert_gate(valid_hidden)) * shared_expert_output
        final_hidden_states.index_add_(0, valid_indices, shared_expert_output)
        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        return final_hidden_states, router_logits


class DenseParameterMatchedFFN(nn.Module):
    def __init__(self, config: AblationConfig):
        super().__init__()
        reference_layer = SparseExpertsLayer(config)
        reference_params = sum(p.numel() for p in reference_layer.parameters())
        per_width_params = 3 * config.hidden_size
        dense_width = max(1, reference_params // per_width_params)
        remainder = max(0, reference_params - dense_width * per_width_params)
        self.block = TemporalBlock(
            hidden_size=config.hidden_size,
            intermediate_size=dense_width,
            hidden_act=config.hidden_act,
        )
        self.param_reserve = nn.Parameter(torch.zeros(remainder), requires_grad=True) if remainder > 0 else None

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor):
        del attention_mask
        return self.block(hidden_states), None


class AttentionLayer(nn.Module):
    def __init__(self, config: AblationConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.use_learned_time = config.use_learned_time

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        if self.use_learned_time:
            self.learned_time = LearnedTimeEmbedding(self.hidden_size)
            self.rotary_emb = None
        else:
            self.learned_time = None
            self.rotary_emb = ContinuousTimeRotaryEmbedding(self.head_dim, base=config.rope_theta)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        time_values: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, q_len, _ = hidden_states.size()
        pad_mask = (attention_mask == 0).squeeze(1).squeeze(1)

        if self.use_learned_time:
            hidden_states = hidden_states + self.learned_time(time_values, pad_mask)

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        pad_mask_f = pad_mask.unsqueeze(-1).to(query_states.dtype)
        query_states = query_states * pad_mask_f
        key_states = key_states * pad_mask_f
        value_states = value_states * pad_mask_f

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if self.rotary_emb is not None:
            query_states, key_states = self.rotary_emb(query_states, key_states, time_values)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        attn_weights = attn_weights + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        return attn_output, None


class EncoderLayer(nn.Module):
    def __init__(self, config: AblationConfig):
        super().__init__()
        self.self_attn = AttentionLayer(config)
        self.ffn_layer = DenseParameterMatchedFFN(config) if config.use_dense_ffn else SparseExpertsLayer(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)

    def _attn_forward(self, hidden_states, attention_mask, time_values):
        return self.self_attn(hidden_states, attention_mask, time_values)

    def _ffn_forward(self, tokens_states, tokens_mask):
        return self.ffn_layer(tokens_states, tokens_mask)

    def forward(self, hidden_states: torch.Tensor, time_values: torch.Tensor, attention_mask: torch.Tensor):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = checkpoint(
            self._attn_forward,
            hidden_states,
            attention_mask,
            time_values,
            use_reentrant=False,
        )
        hidden_states = residual + hidden_states
        eos_states = hidden_states[:, -1, :]

        tokens_states = hidden_states[:, :-1, :]
        tokens_mask = attention_mask[:, :, :, :-1]
        residual = tokens_states
        tokens_states = self.post_attention_layernorm(tokens_states)
        tokens_states, router_logits = checkpoint(
            self._ffn_forward,
            tokens_states,
            tokens_mask,
            use_reentrant=False,
        )
        tokens_states = residual + tokens_states
        hidden_states = torch.cat([tokens_states, eos_states.unsqueeze(1)], dim=1)
        return hidden_states, eos_states, router_logits


class EventEncoder(nn.Module):
    def __init__(self, config: AblationConfig):
        super().__init__()
        self.config = config
        self.embed_layer = InputEmbedding(config)
        self.layers = nn.ModuleList([EncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.cls_norm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_values: torch.FloatTensor,
        time_values: torch.FloatTensor,
        var_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        field_mask: torch.LongTensor,
    ):
        if len(input_values.shape) == 2:
            input_values = input_values.unsqueeze(-1)

        if self.config.zero_time_input:
            time_values = torch.zeros_like(time_values)

        var_ids = var_ids.long()
        inputs_embeds = self.embed_layer(input_values, var_ids, field_mask)
        pad_mask = attention_mask.float()

        if not self.config.use_learned_time:
            time_values = normalize_time_for_ctrope(
                time_values=time_values,
                attention_mask=pad_mask,
                seq_length=input_values.shape[1],
                alpha=1.0,
            )

        attention_mask = (1.0 - pad_mask[:, None, None, :]) * torch.finfo(inputs_embeds.dtype).min
        hidden_states = inputs_embeds
        all_router_logits = ()

        for layer in self.layers:
            hidden_states, eos_states, router_logits = layer(
                hidden_states=hidden_states,
                time_values=time_values,
                attention_mask=attention_mask,
            )
            all_router_logits += (router_logits,)

        hidden_states = self.norm(hidden_states)
        eos_states = self.cls_norm(eos_states)
        return hidden_states, eos_states, all_router_logits
