import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as D
import numpy as np
import random

class PPOSleepDMN:
    """
    稳定的联想插值DMN模块 - 增强版：影响整个ActorCritic网络
    """

    def __init__(self, policy, device='cpu',
                 sleep_steps=20,
                 batch_size=32,
                 assoc_threshold=0.65,
                 assoc_weight=0.8,
                 stability_weight=0.15,
                 consistency_weight=0.05,
                 dm_lr=1e-4,
                 action_dim=None):
        
        self.policy = policy
        self.device = device
        self.sleep_steps = sleep_steps
        self.batch_size = batch_size
        self.assoc_threshold = assoc_threshold
        self.assoc_weight = assoc_weight
        self.stability_weight = stability_weight
        self.consistency_weight = consistency_weight
        self.dm_lr = dm_lr

        # 存储策略的旧版本用于一致性检查
        self.policy_old = None
        
        # 延迟初始化
        self.state_similarity_net = None
        self.dm_optimizer = None
        self.eps = 1e-8

        # 推断动作维度
        self.action_dim = action_dim
        if self.action_dim is None:
            try:
                self.action_dim = self.policy.action_layer[-2].out_features
            except Exception:
                raise ValueError("Please specify action_dim explicitly")

    def _lazy_init_similarity_net(self, sample_state):
        """延迟初始化相似度网络"""
        flat_dim = int(sample_state.numel())
        self.state_similarity_net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64)
        ).to(self.device)

        # 关键修改：优化整个ActorCritic网络 + 相似度网络
        # 包含CNN、Actor头、Critic头所有参数
        policy_params = []
        for name, param in self.policy.named_parameters():
            # 排除不需要训练的参数（如果有的话），这里包含所有参数
            policy_params.append(param)
        
        # 组合所有需要训练的参数
        params = list(policy_params) + list(self.state_similarity_net.parameters())
        
        self.dm_optimizer = torch.optim.Adam(params, lr=self.dm_lr, betas=(0.5, 0.999))

    def sleep_phase(self, memory):
        """
        稳定的联想插值睡眠阶段 - 增强版：影响整个ActorCritic网络
        """
        losses = []
        if len(memory.states) < 8:
            print("⚠️ 经验不足，跳过DMN")
            return losses

        # === 安全性检查：只使用相对安全的经验 ===
        safe_indices = []
        for i, (reward, terminal) in enumerate(zip(memory.rewards, memory.is_terminals)):
            if not terminal and reward >= -1.0:
                safe_indices.append(i)
        
        if len(safe_indices) < 5:
            print("⚠️ 安全经验不足，跳过DMN")
            return losses
            
        safe_states = [memory.states[i] for i in safe_indices]
        safe_actions = [memory.actions[i] for i in safe_indices]

        # 初始化相似度网络
        if self.state_similarity_net is None:
            sample_state = safe_states[0].to(self.device).unsqueeze(0)
            self._lazy_init_similarity_net(sample_state)

        # 保存原始策略状态（用于稳定性约束）
        with torch.no_grad():
            original_policy_state = {k: v.clone() for k, v in self.policy.state_dict().items()}
            
        # 创建策略的旧版本用于一致性检查
        if self.policy_old is None:
            from copy import deepcopy
            self.policy_old = deepcopy(self.policy)
        else:
            # 更新旧策略为当前策略的状态（在DMN开始前）
            self.policy_old.load_state_dict(self.policy.state_dict())

        for step in range(self.sleep_steps):
            # === 1. 安全的联想插值 ===
            assoc_loss = torch.tensor(0.0, device=self.device)
            assoc_count = 0

            # 采样安全状态
            k = min(self.batch_size, len(safe_states))
            sample_indices = random.sample(range(len(safe_states)), k)
            sample_states = torch.stack([safe_states[i].to(self.device) for i in sample_indices])
            sample_actions = torch.tensor([safe_actions[i] for i in sample_indices], device=self.device)

            # 计算状态相似度
            with torch.no_grad():
                abstract = self.state_similarity_net(sample_states)
                normed = F.normalize(abstract, dim=1)
                sim_matrix = torch.matmul(normed, normed.T)
            
            # 找到高度相似的状态对
            idxs = torch.nonzero((sim_matrix > self.assoc_threshold).triu(diagonal=1))
            
            for i, j in idxs[:8]:  # 增加到8对，增强影响
                i, j = i.item(), j.item()
                state_i = sample_states[i:i+1]
                state_j = sample_states[j:j+1]
                action_i = sample_actions[i]
                action_j = sample_actions[j]
                
                # 控制插值范围
                alpha = 0.3 + 0.4 * random.random()
                
                # 轻微插值 + 极小噪声
                mixed = alpha * state_i + (1 - alpha) * state_j
                mixed = mixed + torch.randn_like(mixed) * 0.01
                
                # 获取三个状态的策略和价值
                probs_mixed, value_mixed = self.policy.forward(mixed)
                probs_i, value_i = self.policy.forward(state_i)
                probs_j, value_j = self.policy.forward(state_j)
                
                dist_mixed = D.Categorical(probs_mixed.clamp(min=1e-8))
                dist_i = D.Categorical(probs_i.clamp(min=1e-8))
                dist_j = D.Categorical(probs_j.clamp(min=1e-8))
                
                # === 关键增强：同时优化策略和价值 ===
                # 策略一致性
                kl_to_i = D.kl.kl_divergence(dist_mixed, dist_i)
                kl_to_j = D.kl.kl_divergence(dist_mixed, dist_j)
                
                target_kl = alpha * kl_to_i + (1 - alpha) * kl_to_j
                current_kl = (kl_to_i + kl_to_j) / 2
                
                # 价值一致性 - 新增：确保价值估计的平滑性
                target_value = alpha * value_i + (1 - alpha) * value_j
                value_consistency = F.mse_loss(value_mixed, target_value.detach())
                
                # 组合策略和价值损失
                assoc_loss = assoc_loss + (current_kl - target_kl).abs() + 0.3 * value_consistency
                assoc_count += 1

            if assoc_count > 0:
                assoc_loss = assoc_loss / assoc_count

            # === 2. 策略稳定性约束 ===
            stability_loss = torch.tensor(0.0, device=self.device)
            
            current_state_dict = self.policy.state_dict()
            for key in original_policy_state:
                # 关键修改：包含所有网络层，不仅仅是CNN
                if key in current_state_dict:
                    stability_loss = stability_loss + F.mse_loss(
                        current_state_dict[key], original_policy_state[key]
                    )
            
            # 按网络层数归一化
            stability_loss = stability_loss / len(original_policy_state)

            # === 3. 动作一致性约束 ===
            consistency_loss = torch.tensor(0.0, device=self.device)
            
            # 使用保存的旧策略进行一致性检查
            with torch.no_grad():
                original_probs, original_values = self.policy_old.forward(sample_states)
            
            current_probs, current_values = self.policy.forward(sample_states)
            
            dist_original = D.Categorical(original_probs.clamp(min=1e-8))
            dist_current = D.Categorical(current_probs.clamp(min=1e-8))
            
            # 关键增强：同时检查策略和价值的一致性
            policy_consistency = D.kl.kl_divergence(dist_current, dist_original).mean()
            value_consistency = F.mse_loss(current_values, original_values.detach()).mean()
            
            consistency_loss = policy_consistency + 0.3 * value_consistency

            # === 总损失 ===
            total_loss = (
                self.assoc_weight * assoc_loss +
                self.stability_weight * stability_loss +
                self.consistency_weight * consistency_loss
            )

            # 温和的梯度更新
            self.dm_optimizer.zero_grad()
            total_loss.backward()
            
            # 关键修改：裁剪整个网络的梯度
            torch.nn.utils.clip_grad_norm_(
                list(self.policy.parameters()) + list(self.state_similarity_net.parameters()),
                max_norm=0.02
            )
            
            self.dm_optimizer.step()

            losses.append({
                'total': total_loss.item(),
                'consolidation': assoc_loss.item() if assoc_count > 0 else 0.0,
                'optimization': stability_loss.item(),
                'efficiency': consistency_loss.item(),
                'success_experiences': assoc_count
            })

        return losses

    def _analyze_safety(self, memory):
        """分析记忆安全性"""
        if len(memory.rewards) == 0:
            return 0.0
        
        safe_count = 0
        for reward, terminal in zip(memory.rewards, memory.is_terminals):
            if not terminal and reward >= -1.0:
                safe_count += 1
        
        return safe_count / len(memory.rewards)