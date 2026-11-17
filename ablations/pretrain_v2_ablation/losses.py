import math

import torch
import torch.nn.functional as F


class MoERegularization:
    @staticmethod
    def load_balance_loss(expert_logits: torch.Tensor, num_experts: int, importance_weight: float = 0.01):
        expert_probs = F.softmax(expert_logits, dim=-1)
        expert_usage = expert_probs.mean(dim=0)
        entropy = -(expert_usage * torch.log(expert_usage + 1e-9)).sum()
        balance_loss = (math.log(num_experts) - entropy) / math.log(num_experts)
        return importance_weight * balance_loss

    @staticmethod
    def importance_loss(expert_logits: torch.Tensor, importance_weight: float = 0.01):
        expert_probs = F.softmax(expert_logits, dim=-1)
        importance = torch.mean(expert_probs ** 2, dim=0)
        return importance_weight * torch.var(importance)

    @staticmethod
    def top_k_gating_loss(expert_logits: torch.Tensor, k: int, sparsity_weight: float = 0.01):
        _, topk_indices = torch.topk(expert_logits, k=k, dim=-1)
        mask = torch.zeros_like(expert_logits)
        mask.scatter_(-1, topk_indices, 1.0)
        non_topk_logits = expert_logits * (1 - mask)
        return sparsity_weight * torch.mean(non_topk_logits ** 2)

