import torch
import torch.nn as nn
import numpy as np
from CNNActorCritic import CNNActorCritic
from PPOSleepDMN import PPOSleepDMN

device = 'cpu'

class PPO:
    def __init__(self, input_channels, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,
                 dmn_sleep_interval=30,  # 每50次PPO更新运行一次DMN
                 dmn_sleep_steps=8,
                 dm_lr=5e-6,
                 sync_policy_old_after_dmn=True):
        
        self.lr = lr
        self.betas = betas
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs

        self.policy = CNNActorCritic(input_channels=4, action_dim=action_dim).to(device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr, betas=betas)
        self.policy_old = CNNActorCritic(input_channels=4, action_dim=action_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.MseLoss = nn.MSELoss()

        # DMN集成
        self.update_count = 0
        self.dmn_sleep_interval = dmn_sleep_interval
        self.sleep_dmn = PPOSleepDMN(
            self.policy, 
            device=device, 
            sleep_steps=dmn_sleep_steps,
            dm_lr=dm_lr, 
            action_dim=action_dim
        )
        self.sync_policy_old_after_dmn = sync_policy_old_after_dmn

    def update(self, memory):
        # Monte Carlo estimate of state rewards:
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        # Normalizing the rewards:
        rewards = torch.tensor(rewards).to(device).to(torch.float32)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)

        # convert list to tensor
        old_actions = torch.tensor(memory.actions, dtype=torch.long).to(device)
        old_logprobs = torch.tensor(memory.logprobs, dtype=torch.float32).to(device)
        old_states = torch.stack(memory.states).to(device)

        # Optimize policy for K epochs:
        for _ in range(self.K_epochs):
            # Evaluating old actions and values :
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            # Finding the ratio (pi_theta / pi_theta__old):
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # Finding Surrogate Loss:
            advantages = rewards - state_values.detach()
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * advantages
            loss = -torch.min(surr1, surr2) + 0.5*self.MseLoss(state_values, rewards) - 0.1*dist_entropy
            loss = loss.to(torch.float32)
            
            # take gradient step
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()

        # Copy new weights into old policy:
        self.policy_old.load_state_dict(self.policy.state_dict())

        # DMN触发 - 定期运行
        self.update_count += 1
        sleep_losses = None
        
        # 添加调试信息
        if self.update_count % 10 == 0:
            print(f"📊 PPO更新计数: {self.update_count}, 距离下次DMN还需: {self.dmn_sleep_interval - (self.update_count % self.dmn_sleep_interval)}次")
        
        if (self.update_count % self.dmn_sleep_interval) == 0:
            print(f"🧠 触发DMN睡眠阶段 (第{self.update_count}次更新)")
            sleep_losses = self.sleep_dmn.sleep_phase(memory)
            
            if sleep_losses is not None and len(sleep_losses) > 0:
                last_loss = sleep_losses[-1]
                print(f"🧠 大脑休整 - 总损失: {last_loss['total']:.6f}, "
                      f"记忆巩固: {last_loss['consolidation']:.6f}, "
                      f"特征优化: {last_loss['optimization']:.6f}, "
                      f"策略效率: {last_loss['efficiency']:.6f}, "
                      f"成功经验: {last_loss['success_experiences']}")
            else:
                print("❌ DMN返回空结果，可能经验不足")
            
            # 可选：同步策略
            if sleep_losses is not None and self.sync_policy_old_after_dmn:
                self.policy_old.load_state_dict(self.policy.state_dict())

        return sleep_losses