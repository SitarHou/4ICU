
from typing import List, Optional
from transformers import PretrainedConfig
from transformers.utils import logging

class Config(PretrainedConfig):
    model_type = "hip"
    keys_to_ignore_at_inference = [" "]

    def __init__(
            self,
            input_size: int = 1,
            d_static: int = 22,
            static_hidden_dim: int = 256,
            hidden_size: int = 256,
            intermediate_size: int = 128,
            K: int=5,
            num_experts_per_tok: int = 2,
            num_experts: int = 8,
            num_attention_heads: int = 4,
            num_key_value_heads: int = 4,
            max_position_embeddings: int = 32768,
            hidden_act: str = "silu",
            num_var: int = 51,
            head_dim: int = 2,
            rms_norm_eps: float = 1e-6,
            rope_theta: int = 10000,
            num_hidden_layers: int = 4,
            attention_dropout: float = 0.3,
            time_aware_rotary: bool = True,
            dropout: float = 0.3,
            use_cache: bool = True,
            top_k: int  = 5,
            load_balance_weight: float = 0.001,
            importance_weight: float = 0.001,
            sparsity_weight: float = 0.001,
            num_classes: int = 2,
            pred_dims : List[int] = [256, 128],
            pred_dropout: float = 0.3,
            use_batch_norm: bool = True,
            freeze_encoder: bool = True,
            class_weights: int = 1,
            lr: float = 5e-5,
            weight_decay: float = 1e-6,
            early_stopping_patience: int = 10,
            finetune: bool = False,
            temperature : float = 0.1

    ):
        #pretrain param
        self.input_size = input_size
        self.hidden_size = hidden_size # input_size -->hidden_size
        self.K = K
        self.num_experts_per_tok = num_experts_per_tok # independent experts
        self.num_experts = num_experts
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.max_position_embeddings = max_position_embeddings
        self.hidden_act = hidden_act
        self.num_var = num_var
        self.head_dim = head_dim
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.num_hidden_layers = num_hidden_layers
        self.attention_dropout = attention_dropout
        self.intermediate_size = intermediate_size
        self.time_aware_rotary = time_aware_rotary
        self.dropout = dropout
        self.use_cache = use_cache
        self.top_k = top_k

        self.finetune = finetune
        self.temperature = temperature

        #pretrain loss param
        self.load_balance_weight = load_balance_weight
        self.importance_weight = importance_weight
        self.sparsity_weight = sparsity_weight

        #finetune param
        self.num_classes = num_classes
        self.d_static = d_static
        self.static_hidden_dim = static_hidden_dim
        self.pred_dims = pred_dims
        self.pred_dropout = pred_dropout
        self.use_batch_norm = use_batch_norm

        #finetune trainer param
        self.freeze_encoder = freeze_encoder
        self.class_weights = class_weights

        self.lr = lr
        self.weight_decay = weight_decay
        self.early_stopping_patience = early_stopping_patience


