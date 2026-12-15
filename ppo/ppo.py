import torch
import torch.nn as nn
import torch.nn.functional as F
from ActorCritic import ActorCritic

device = 'cpu'

class PPO:
    def __init__(self, state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip, padding_size, attention_type='spatial'):
        self.lr = lr
        self.betas = betas
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.lam = 0.95  # lambda for GAE

        self.policy = ActorCritic(state_dim, action_dim, n_latent_var, padding_size, attention_type).to(device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr, betas=betas)
        # 添加学习率调度器
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1000, gamma=0.9)
        self.policy_old = ActorCritic(state_dim, action_dim, n_latent_var, padding_size, attention_type).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.MseLoss = nn.MSELoss()
    
    

    # def update(self, memory):
    #     # Monte Carlo estimate of state rewards:
    #     rewards = []
    #     discounted_reward = 0
    #     for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
    #         if is_terminal:
    #             discounted_reward = 0
    #         discounted_reward = reward + (self.gamma * discounted_reward)
    #         rewards.insert(0, discounted_reward)

    #     # Normalizing the rewards:
    #     rewards = torch.tensor(rewards).to(device).to(torch.float32)
    #     rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)     #加上 1e-5 是防止标准差为 0 时导致除零错误。

    #     # convert list to tensor
    #     old_states = torch.stack(memory.states).to(device).detach().to(torch.float32)
    #     old_actions = torch.stack(memory.actions).to(device).detach().to(torch.float32)
    #     old_logprobs = torch.stack(memory.logprobs).to(device).detach().to(torch.float32)

    #     # Optimize policy for K epochs:
    #     for _ in range(self.K_epochs):
    #         # Evaluating old actions and values :
    #         logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
    #         # Finding the ratio (pi_theta / pi_theta__old):
    #         ratios = torch.exp(logprobs - old_logprobs.detach())

    #         # Finding Surrogate Loss:
    #         advantages = rewards - state_values.detach()
    #         surr1 = ratios * advantages
    #         surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * advantages
    #         # loss = -torch.min(surr1, surr2) + 0.5*self.MseLoss(state_values, rewards) - 0.1*dist_entropy
    #         loss = -torch.min(surr1, surr2) + 0.5*self.MseLoss(state_values, rewards) - 0.2*dist_entropy
    #         loss =loss.to(torch.float32)
    #         # take gradient step
    #         self.optimizer.zero_grad()
    #         loss.mean().backward()
    #         self.optimizer.step()

    #     # Copy new weights into old policy:
    #     self.policy_old.load_state_dict(self.policy.state_dict())

    
    #GAE
    def compute_gae(self, rewards, dones, values):
        advantages = []
        gae = 0
        next_value = 0

        for i in reversed(range(len(rewards))):
            mask = 1 - int(dones[i])
            delta = rewards[i] + self.gamma * next_value * mask - values[i]
            gae = delta + self.gamma * self.lam * mask * gae
            advantages.insert(0, gae)
            next_value = values[i]
        return advantages

    #GAE
    def update(self, memory):
        # Convert memory to tensor
        old_states = torch.stack(memory.states).to(device).detach().to(torch.float32)
        old_actions = torch.stack(memory.actions).to(device).detach()
        old_logprobs = torch.stack(memory.logprobs).to(device).detach().to(torch.float32)

        # Get state values from current policy
        with torch.no_grad():
            state_values = self.policy.value_layer(old_states).squeeze().cpu().numpy()


        # Compute GAE advantage
        rewards = memory.rewards
        dones = memory.is_terminals
        advantages = self.compute_gae(rewards, dones, state_values)
        returns = advantages + state_values

        advantages = torch.tensor(advantages, dtype=torch.float32).to(device)
        returns = torch.tensor(returns, dtype=torch.float32).to(device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)

        # Training
        for _ in range(self.K_epochs):
             #logprobs & entropy 来自action_layer, state_values_now 来自critic_layer
            logprobs, state_values_now, dist_entropy = self.policy.evaluate(old_states, old_actions) 
            ratios = torch.exp(logprobs - old_logprobs)   #ratios是新策略与旧策略倾向采取这个动作的比例

            surr1 = ratios * advantages     #advantages是在这个state下这个动作比平均表现好多少或差多少，平均表现是所有可采取的动作加权（期望）
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values_now, returns) - 0.1 * dist_entropy
            loss = loss.mean()


            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())

 
    def updateCut(self, memory, actions_train):
        old_states = torch.stack(memory.states).to(device).detach().to(torch.float32)
        old_actions = torch.stack(memory.actions).to(device).detach()
        old_logprobs = torch.stack(memory.logprobs).to(device).detach().to(torch.float32)
        actions_train = torch.tensor(actions_train, dtype=torch.float32).to(device)

        # Get state values from current policy
        with torch.no_grad():
            state_values = self.policy.value_layer(old_states).squeeze().cpu().numpy()


        # Compute GAE advantage
        rewards = memory.rewards
        dones = memory.is_terminals
        advantages = self.compute_gae(rewards, dones, state_values)
        returns = advantages + state_values

        advantages = torch.tensor(advantages, dtype=torch.float32).to(device)
        returns = torch.tensor(returns, dtype=torch.float32).to(device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)

        # Training
        for _ in range(self.K_epochs):
            logprobs, state_values_now, dist_entropy = self.policy.evaluate(old_states, old_actions)
           
            # ratios = torch.exp(old_logprobs - logprobs)
            # surr1 = ratios * advantages  
            # surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            # loss = torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values_now, returns) - 0.1 * dist_entropy
            # loss = loss.mean()

            bc_loss = -logprobs.mean() * 0.1  
            value_loss = 0.5 * self.MseLoss(state_values_now, returns)
            loss =  value_loss - 0.1 * dist_entropy

            # loss = bc_loss + value_loss - 0.1 * dist_entropy
            loss = loss.mean()


            # bc_loss = F.mse_loss(old_actions, actions_train)
            # loss = loss + bc_loss *100



            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
     

    def updateBehaviorCloning(self, memory, expert_actions):
        old_states = torch.stack(memory.states).to(device).detach().to(torch.float32)
        old_actions = torch.stack(memory.actions).to(device).detach()
        old_logprobs = torch.stack(memory.logprobs).to(device).detach().to(torch.float32)
        expert_actions = torch.tensor(expert_actions, dtype=torch.float32).to(device)

        # Get state values from current policy
        with torch.no_grad():
            state_values = self.policy.value_layer(old_states).squeeze().cpu().numpy()

        # Compute GAE advantage
        rewards = memory.rewards
        dones = memory.is_terminals
        advantages = self.compute_gae(rewards, dones, state_values)
        returns = advantages + state_values

        advantages = torch.tensor(advantages, dtype=torch.float32).to(device)
        returns = torch.tensor(returns, dtype=torch.float32).to(device)

        # Normalize advantages with more stable normalization
        if advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        else:
            advantages = advantages - advantages.mean()

        # Training
        for _ in range(self.K_epochs):
            logprobs, state_values_now, dist_entropy = self.policy.evaluate(old_states, old_actions)
            ratios = torch.exp(logprobs - old_logprobs)

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            # PPO loss components
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * self.MseLoss(state_values_now, returns)
            entropy_loss = -0.1 * dist_entropy.mean()
            
            # Behavior cloning loss with reduced weight
            bc_loss = F.mse_loss(old_actions, expert_actions)
            
            # Combine losses with proper weighting and scaling
            total_loss = (policy_loss + value_loss + entropy_loss) / 100 + 0.05 * bc_loss
            
            # print(f"Policy Loss: {policy_loss:.4f}, Value Loss: {value_loss:.4f}, "
            #       f"Entropy Loss: {entropy_loss:.4f}, BC Loss: {bc_loss:.4f}, "
            #       f"Total Loss: {total_loss:.4f}")

            self.optimizer.zero_grad()
            total_loss.backward()
            
            # Gradient clipping to prevent explosion
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
            
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
     
