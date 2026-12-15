import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as D
import numpy as np
import random

class PPOSleepDMN:
    """
    模拟人类休息时大脑自动休整的DMN模块
    """
    def __init__(self, policy, device='cpu',
                 sleep_steps=8,
                 batch_size=16,
                 consolidation_weight=0.4,
                 optimization_weight=0.3,  
                 stability_weight=0.3,
                 dm_lr=5e-6,
                 action_dim=None):
        
        self.policy = policy
        self.device = device
        self.sleep_steps = sleep_steps
        self.batch_size = batch_size
        self.consolidation_weight = consolidation_weight
        self.optimization_weight = optimization_weight
        self.stability_weight = stability_weight
        self.dm_lr = dm_lr

        self.dm_optimizer = None
        self.eps = 1e-8

        self.action_dim = action_dim
        if self.action_dim is None:
            try:
                self.action_dim = self.policy.action_layer[-2].out_features
            except Exception:
                raise ValueError("Please specify action_dim explicitly")

    def _lazy_init_optimizer(self):
        """延迟初始化优化器，只优化CNN特征提取器"""
        if self.dm_optimizer is None:
            cnn_params = [p for n, p in self.policy.named_parameters() 
                         if n.startswith('cnn')]
            self.dm_optimizer = torch.optim.Adam(cnn_params, lr=self.dm_lr, betas=(0.5, 0.999))

    def sleep_phase(self, memory):
        """
        模拟大脑休息时的自动休整过程
        """
        losses = []
        if len(memory.states) < 10:
            return losses

        self._lazy_init_optimizer()

        # 保存训练前的策略状态
        with torch.no_grad():
            policy_state_before = {k: v.clone() for k, v in self.policy.state_dict().items()}

        for step in range(self.sleep_steps):
            # 1. 记忆巩固：强化成功经验
            consolidation_loss = torch.tensor(0.0, device=self.device)
            consolidation_count = 0

            # 寻找高质量的成功经验
            success_indices = []
            for i, (reward, terminal) in enumerate(zip(memory.rewards, memory.is_terminals)):
                if terminal and reward > 0:  # 成功到达目标
                    success_indices.append(i)

            if len(success_indices) >= 3:
                batch_size = min(6, len(success_indices))
                indices = random.sample(success_indices, batch_size)
                
                batch_states = torch.stack([memory.states[i].to(self.device) for i in indices])
                batch_actions = torch.tensor([memory.actions[i] for i in indices], device=self.device)
                
                probs, _ = self.policy.forward(batch_states)
                action_probs = probs[range(batch_size), batch_actions]
                
                consolidation_loss = -torch.log(action_probs + 1e-8).mean() * 0.1
                consolidation_count = batch_size

            # 2. 特征优化：提高状态表示的效率
            optimization_loss = torch.tensor(0.0, device=self.device)
            
            sample_size = min(self.batch_size, len(memory.states))
            sample_indices = random.sample(range(len(memory.states)), sample_size)
            sample_states = torch.stack([memory.states[i].to(self.device) for i in sample_indices])
            
            features = self.policy.cnn(sample_states)
            feature_norms = torch.norm(features, dim=1)
            target_norm = 2.0
            optimization_loss = F.mse_loss(feature_norms, torch.ones_like(feature_norms) * target_norm)

            # 3. 策略效率优化：减少不确定性
            efficiency_loss = torch.tensor(0.0, device=self.device)
            
            probs, _ = self.policy.forward(sample_states)
            dist = D.Categorical(probs.clamp(min=1e-8))
            entropy = dist.entropy()
            
            target_entropy = 0.5
            efficiency_loss = F.mse_loss(entropy, torch.ones_like(entropy) * target_entropy)

            # 4. 稳定性约束：防止休整破坏已有知识
            stability_loss = torch.tensor(0.0, device=self.device)
            
            current_state_dict = self.policy.state_dict()
            for key in policy_state_before:
                if key in current_state_dict:
                    stability_loss = stability_loss + F.mse_loss(
                        current_state_dict[key], policy_state_before[key]
                    )
            
            stability_loss = stability_loss / len(policy_state_before) * 0.01

            # 总损失
            total_loss = (
                self.consolidation_weight * consolidation_loss +
                self.optimization_weight * (optimization_loss + efficiency_loss) +
                self.stability_weight * stability_loss
            )

            # 极温和的梯度更新
            self.dm_optimizer.zero_grad()
            total_loss.backward()
            
            torch.nn.utils.clip_grad_norm_(
                [p for n, p in self.policy.named_parameters() if n.startswith('cnn')],
                max_norm=0.01
            )
            
            self.dm_optimizer.step()

            losses.append({
                'total': total_loss.item(),
                'consolidation': consolidation_loss.item() if consolidation_count > 0 else 0.0,
                'optimization': optimization_loss.item(),
                'efficiency': efficiency_loss.item(),
                'stability': stability_loss.item(),
                'success_experiences': len(success_indices)
            })

        return losses