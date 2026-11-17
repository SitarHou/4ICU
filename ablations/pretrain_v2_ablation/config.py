from dataclasses import asdict, dataclass, field
from typing import Dict, List

VALID_MODEL_VARIANTS = {
    "zero_var", "zero_time", "learned_time", "dense_ffn", "zero_value"
}

@dataclass
class AblationConfig:
    model_variant: str = "baseline"
    input_size: int = 1
    hidden_size: int = 256
    intermediate_size: int = 128
    num_experts_per_tok: int = 2
    num_experts: int = 8
    num_attention_heads: int = 4
    num_key_value_heads: int = 4
    max_position_embeddings: int = 32768
    hidden_act: str = "silu"
    num_var: int = 51
    rms_norm_eps: float = 1e-6
    rope_theta: int = 10000
    num_hidden_layers: int = 4
    attention_dropout: float = 0.3
    dropout: float = 0.3
    use_cache: bool = True
    top_k: int = 5
    load_balance_weight: float = 0.001
    importance_weight: float = 0.001
    sparsity_weight: float = 0.001
    lr: float = 5e-5
    weight_decay: float = 1e-6
    temperature: float = 0.1
    warmup_moe_epochs: int = 10
    value_event_only_epochs: int = 5
    epochs: int = 50
    seed: int = 42
    batch_size: int = 8
    cache_size: int = 50
    dataset: str = "sicdb"
    resolution: str = "10"
    data_root: str = r"D:\4ICU"
    output_root: str = "ablations/pretrain_v2_ablation/outputs"
    bucket_boundaries: List[int] = field(default_factory=lambda: [600, 800, 900, 950, 1000, 1100, 1200])
    freeze_encoder: bool = True
    finetune_epochs: int = 50
    finetune_lr: float = 5e-5
    finetune_weight_decay: float = 1e-5
    finetune_patience: int = 10
    finetune_train_moe: bool = True

    def __post_init__(self) -> None:
        if self.model_variant not in VALID_MODEL_VARIANTS:
            raise ValueError(
                f"Unsupported model_variant={self.model_variant}. "
                f"Choose from {sorted(VALID_MODEL_VARIANTS)}"
            )

    @property
    def zero_value_input(self) -> bool:
        return self.model_variant == "zero_value"

    @property
    def zero_var_input(self) -> bool:
        return self.model_variant == "zero_var"

    @property
    def zero_time_input(self) -> bool:
        return self.model_variant == "zero_time"

    @property
    def use_learned_time(self) -> bool:
        return self.model_variant == "learned_time"

    @property
    def use_dense_ffn(self) -> bool:
        return self.model_variant == "dense_ffn"

    @property
    def use_moe(self) -> bool:
        return not self.use_dense_ffn
    
    @property
    def use_value(self) ->bool:
        return not self.zero_value_input
    
    @property
    def use_variable(self) ->bool:
        return not self.zero_var_input
    
    @property
    def use_time(self) ->bool:
        return not self.zero_time_input

    def to_dict(self) -> Dict:
        return asdict(self)
