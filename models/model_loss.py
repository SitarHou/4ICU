import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math
class MoERegularization:
    """MoE模型的正则化项"""
    @staticmethod
    def load_balance_loss(
            expert_logits: torch.Tensor,  # [B, num_experts]
            num_experts: int,
            importance_weight: float = 0.01
    ) -> torch.Tensor:
        """
        负载均衡损失：鼓励experts被均匀使用

        Args:
            expert_logits: expert的logits分数
            num_experts: expert总数
            importance_weight: 重要性权重
        """
        # 计算每个expert被选中的概率

        expert_probs = F.softmax(expert_logits, dim=-1)
        expert_usage = expert_probs.mean(dim=0)  # [num_experts]
        H = -(expert_usage * torch.log(expert_usage + 1e-9)).sum()  # 熵
        balance_loss = (math.log(num_experts) - H) / math.log(num_experts)


        return importance_weight * balance_loss

    @staticmethod
    def importance_loss(
            expert_logits: torch.Tensor,
            importance_weight: float = 0.01
    ) -> torch.Tensor:
        """
        重要性损失：防止某些experts完全不被使用

        使用auxiliary loss来鼓励diversity
        """
        # 计算expert的重要性（使用概率的平方和）
        expert_probs = F.softmax(expert_logits, dim=-1)
        importance = torch.mean(expert_probs ** 2, dim=0)
        importance_loss = torch.var(importance)

        return importance_weight * importance_loss

    @staticmethod
    def top_k_gating_loss(
            expert_logits: torch.Tensor,
            k: int,
            sparsity_weight: float = 0.01
    ) -> torch.Tensor:
        """
        Top-K门控稀疏性损失

        鼓励门控机制只选择少数experts
        """
        # 计算top-k mask
        topk_values, topk_indices = torch.topk(expert_logits, k=k, dim=-1)

        # 创建mask
        mask = torch.zeros_like(expert_logits)
        mask.scatter_(-1, topk_indices, 1.0)

        # 稀疏性损失：惩罚非top-k的logits
        non_topk_logits = expert_logits * (1 - mask)
        sparsity_loss = torch.mean(non_topk_logits ** 2)

        return sparsity_weight * sparsity_loss

class Similarity(nn.Module):
    """
    Dot product or cosine similarity
    """

    def __init__(self, temp):
        super().__init__()
        self.temp = temp
        self.cos = nn.CosineSimilarity(dim=-1)

    def forward(self, x, y):
        return self.cos(x, y) / self.temp