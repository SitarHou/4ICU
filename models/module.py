import math
from typing import Optional, Tuple
import warnings
from torch.utils.checkpoint import checkpoint
from torch import nn
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers.utils import logging
from configs.configuration import Config
from .utils_model import *
from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask
logger = logging.get_logger(__name__)

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)

class InputEmbedding(nn.Module):
    """
    MLP layer to embedding the time-series.
    """
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.input_size = config.input_size  # default 1
        self.hidden_size = config.hidden_size


        self.value_embed = nn.Linear(1, self.hidden_size)
        self.var_embed = nn.Embedding(config.num_var +2 , self.hidden_size)

        self.value_mask_embed = nn.Parameter(torch.zeros(self.hidden_size))
        self.var_mask_embed = nn.Parameter(torch.zeros(self.hidden_size))

        self.act_fn = ACT2FN[config.hidden_act]

        nn.init.normal_(self.value_embed.weight, mean=0.0, std=0.02)

    def forward(self, x, var_ids, mask_type):
        value_emb = self.value_embed(x)
        var_emb = self.var_embed(var_ids)

        value_mask = mask_type == 1  # mask value → only keep var_emb
        id_mask = mask_type == 2  # mask var_id → only keep value_emb
        normal = mask_type == 0  # keep both

        emb = torch.zeros_like(value_emb)
        emb[normal] = value_emb[normal] + var_emb[normal]
        emb[value_mask] = self.value_mask_embed.view(1, 1, -1) + var_emb[value_mask]
        emb[id_mask] = value_emb[id_mask] + self.var_mask_embed.view(1, 1, -1)

        emb = self.act_fn(emb)
        return emb

class ContinuousTimeRotaryEmbedding(nn.Module):
    """Continuous-Time Rotary Positional Encoding (CT-RoPE) based on paper description."""
    def __init__(self, dim, base=10000.0, device=None):
        super().__init__()
        self.dim = dim
        self.base = float(base)

        # Angular frequencies omega_i = base^(-2i/d)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False) # [dim / 2]

        # formula theta_i(t) = omega_i * t.
        # Caching for cos/sin values
        self._cos_cached = None
        self._sin_cached = None
        self._last_t_hash = None # Cache based on time_values tensor content

    def _compute_cos_sin(self, t: torch.Tensor, device: torch.device, dtype: torch.dtype):
        """Compute cos/sin embeddings based on time values t."""
        # Simple hash: use sum and shape
        current_hash = (t.sum().item(), t.shape, device, dtype)
        if current_hash == self._last_t_hash and self._cos_cached is not None:
            # Ensure cache is on correct device/dtype
            if self._cos_cached.device == device and self._cos_cached.dtype == dtype:
                 return self._cos_cached, self._sin_cached

        # Compute angles theta_i(t) = omega_i * t
        # t shape: [batch, seq_len]
        # inv_freq shape: [dim/2]
        # freqs shape: [batch, seq_len, dim/2]
        freqs = torch.einsum('b s, d -> b s d', t.to(device=device, dtype=torch.float32), self.inv_freq)

        # Concatenate for full dimension embedding
        emb = torch.cat((freqs, freqs), dim=-1) # Shape [batch, seq_len, dim]

        # Add head dimension for broadcasting: [batch, 1, seq_len, dim]
        emb = emb.unsqueeze(1)

        cos = emb.cos().to(dtype)
        sin = emb.sin().to(dtype)

        # Update cache
        self._cos_cached = cos
        self._sin_cached = sin
        self._last_t_hash = current_hash
        return cos, sin

    def forward(self, q: torch.Tensor, k: torch.Tensor, time_values: torch.Tensor):
        """Apply CT-RoPE using absolute time_values."""
        # q, k shape: [batch, num_heads, seq_len, head_dim]
        # time_values shape: [batch, seq_len]
        batch_size, num_heads, seq_len, head_dim = q.shape

        if head_dim != self.dim:
             raise ValueError(f"Input head dimension {head_dim} must match RoPE dimension {self.dim}")
        if time_values.shape != (batch_size, seq_len):
             # Handle potential mismatch during generation with KV cache
             if q.shape[2] == 1 and time_values.shape[1] == 1: # Common case for single new token
                 pass # time_values is correctly shaped
             else:
                raise ValueError(f"time_values shape mismatch. Expected BxL = ({batch_size}, {seq_len}), got {time_values.shape}")

        cos, sin = self._compute_cos_sin(time_values, q.device, q.dtype) # Shape [B, 1, L, D]

        # Apply rotation
        q_embed = (q * cos) + (rotate_half(q) * sin)
        k_embed = (k * cos) + (rotate_half(k) * sin)
        return q_embed, k_embed, cos, sin


class RMSNorm(torch.nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class TemporalBlock(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


# Copied from time_moe.models.modeling_time_moe
class SparseExpertsLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.norm_topk_prob = True

        moe_intermediate_size = self.config.intermediate_size // self.top_k

        # gating
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)

        self.experts = nn.ModuleList(
            [TemporalBlock(
                hidden_size=self.config.hidden_size,
                intermediate_size=moe_intermediate_size,
                hidden_act=self.config.hidden_act,
            ) for _ in range(self.num_experts)]
        )

        self.shared_expert = TemporalBlock(
            hidden_size=self.config.hidden_size,
            intermediate_size=self.config.intermediate_size,
            hidden_act=self.config.hidden_act,
        )
        self.shared_expert_gate = torch.nn.Linear(config.hidden_size, 1, bias=False)

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1:
                if 'gate' in name:
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(self.num_experts))
                else:
                    nn.init.xavier_uniform_(p)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor):
        """ """
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        attention_mask = attention_mask > -1e4
        attention_mask = attention_mask.view(-1)

        valid_hidden = hidden_states[attention_mask]

        # router_logits -> (batch * sequence_length, n_experts)
        router_logits = self.gate(valid_hidden)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)

        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)

        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(valid_hidden.dtype)

        final_hidden_states = torch.zeros_like(hidden_states)

        # One hot encode the selected experts to create an expert mask
        # this will be used to easily index which expert is going to be sollicitated
        expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)
        valid_indices = attention_mask.nonzero(as_tuple=False).squeeze(1)
        # Loop over all available experts in the model and perform the computation on each expert
        for expert_idx in range(self.num_experts):
            idx, token_idx = torch.where(expert_mask[expert_idx])

            if token_idx.numel() == 0:
                continue

            expert_in = valid_hidden[token_idx]
            expert_out = self.experts[expert_idx](expert_in)

            expert_out = expert_out * routing_weights[token_idx, idx, None]

            final_hidden_states.index_add_(0, valid_indices[token_idx], expert_out)

        shared_expert_output = self.shared_expert(valid_hidden)
        shared_expert_output = F.sigmoid(self.shared_expert_gate(valid_hidden)) * shared_expert_output

        final_hidden_states.index_add_(0, valid_indices, shared_expert_output)
        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)

        return final_hidden_states, router_logits


class AttentionLayer(nn.Module):
    """
    Multi-headed attention from 'Attention Is All You Need' paper. Modified to use sliding window attention: Longformer
    and "Generating Long Sequences with Sparse Transformers".
    """

    def __init__(self, config: Config, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_var = config.num_var
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_padding = True
        self.attention_dropout = config.attention_dropout

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.rotary_emb = ContinuousTimeRotaryEmbedding(
            self.head_dim,
            base=self.rope_theta,
        )

    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            output_attentions: bool = False,
            time_values: Optional[torch.Tensor] = None,
            **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )

        self._time_aware_rotary_flag = True
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        pad_mask = (attention_mask == 0).squeeze(1).squeeze(1)
        pad_mask_f = pad_mask.unsqueeze(-1).to(query_states.dtype)
        query_states = query_states * pad_mask_f

        key_states = key_states * pad_mask_f
        value_states = value_states * pad_mask_f
        time_values= time_values * pad_mask

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        time_values_for_rope = time_values
        query_states, key_states, cos, sin = self.rotary_emb(query_states, key_states, time_values_for_rope)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if self.is_padding:
            attn_weights = attn_weights + attention_mask

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights


class EncoderLayer(nn.Module):
    def __init__(self, config: Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx

        self.self_attn = AttentionLayer(config, layer_idx)

        self.ffn_layer = SparseExpertsLayer(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)


    def _attn_forward(self, hidden_states, attention_mask, time_values, output_attentions):
        out, self_attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            time_values=time_values,
        )
        return out, self_attn_weights

    def _moe_forward(self, tokens_states, tokens_mask):
        out, router_logits = self.ffn_layer(tokens_states, tokens_mask)
        return out, router_logits

    def forward(
            self,
            hidden_states: torch.Tensor,
            time_values: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            output_attentions: Optional[bool] = False,
            **kwargs,
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, Optional[torch.FloatTensor], Optional[torch.FloatTensor]]:
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. "
                "Please make sure use `attention_mask` instead.`"
            )

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights = checkpoint(
            self._attn_forward,
            hidden_states,
            attention_mask,
            time_values,
            output_attentions,
            use_reentrant=False
        )


        hidden_states = residual + hidden_states
        eos_states = hidden_states[:, -1, :]  # [B, H]

        tokens_states = hidden_states[:, :-1, :]  # [B, T-1, H]
        tokens_mask = attention_mask[:, :, :, :-1]

        residual = tokens_states
        tokens_states = self.post_attention_layernorm(tokens_states)

        tokens_states, router_logits = checkpoint(
            self._moe_forward,
            tokens_states,
            tokens_mask,
            use_reentrant=False
        )

        tokens_states = residual + tokens_states
        hidden_states = torch.cat([tokens_states, eos_states.unsqueeze(1)],dim=1)

        if not output_attentions:
            self_attn_weights = None

        return hidden_states, eos_states, self_attn_weights, router_logits


class EventEncoder(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.embed_layer = InputEmbedding(config)
        self.layers = nn.ModuleList(
            [EncoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.config = config
        # Force eager implementation if CT-RoPE is used, as Flash Attention adaptation is complex.
        self._attn_implementation = config._attn_implementation
        if config.time_aware_rotary and self._attn_implementation == "flash_attention_2":
            logger.warning("CT-RoPE requires specific adaptations for Flash Attention. Falling back to 'eager'.")
            self._attn_implementation = "eager"  # Force eager for CT-RoPE

        self.norm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.cls_norm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False

    def get_input_embeddings(self):
        return self.embed_layer.emb_layer

    def set_input_embeddings(self, value):
        self.embed_layer.emb_layer = value

    def forward(
            self,
            input_values: torch.FloatTensor = None,
            time_values: Optional[torch.FloatTensor] = None,
            var_ids: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            field_mask: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            output_eos_states: Optional[bool] = None,
            return_dict: Optional[bool] = None):
        use_cache = use_cache if use_cache is not None else self.config.use_cache


        if len(input_values.shape) == 2:
            input_values.unsqueeze_(dim=-1)

        _, seq_length, _ = input_values.shape


        bs = int(input_values.shape[0]/4)
        var_ids = var_ids.long()
        inputs_embeds = self.embed_layer(input_values, var_ids, field_mask)

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        if time_values is not None and getattr(self.config, "time_aware_rotary", False):
            alpha = getattr(self.config, "time_scale", 1.0)
            time_values, t_min, t_max = normalize_time_for_ctrope(
                time_values=time_values,
                attention_mask=attention_mask,
                seq_length=seq_length,
                alpha=alpha,
            )

        # --- Attention Mask ---
        # Uses HF utility to create 4D causal mask. Mask includes past length.
        # Note: time_values is not used here, mask is based on sequence structure/padding

        attention_mask = (1.0 - attention_mask.float()[:, None, None, :]) \
                       * torch.finfo(inputs_embeds.dtype).min
        hidden_states = inputs_embeds

        all_router_logits = ()

        for encoder_layer in self.layers:
            layer_outputs = encoder_layer(
                hidden_states,
                time_values=time_values,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                var_ids=var_ids,
                field_mask=field_mask
            )

            hidden_states = layer_outputs[0]
            eos_states = layer_outputs[1]
            all_router_logits += (layer_outputs[-1],)


        hidden_states = self.norm(hidden_states)

        eos_states = self.cls_norm(eos_states)

        return hidden_states, eos_states, all_router_logits
