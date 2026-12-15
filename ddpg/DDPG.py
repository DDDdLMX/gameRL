import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from ActorNet import ActorNet
from CriticNet import CriticNet

# 从main.py导入超参数
MEMORY_CAPACITY = 10000
BATCH_SIZE = 64
LR_ACTOR = 0.001
LR_CRITIC = 0.002
GAMMA = 0.95
TAU = 0.01

class DDPG(object):
    def __init__(self, a_dim, s_dim, a_bound):
        self.a_dim, self.s_dim, self.a_bound = a_dim, s_dim, a_bound
        #s_dim个state, s_dim个next_state, a_dim个action, 1个reward
        self.memory = np.zeros((MEMORY_CAPACITY, s_dim * 2 + a_dim + 1), dtype=np.float32)
        self.pointer = 0 # serves as updating the memory data
        # Create the 4 network objects
        self.actor_eval = ActorNet(s_dim, a_dim)
        self.actor_target = ActorNet(s_dim, a_dim)
        self.critic_eval = CriticNet(s_dim, a_dim)
        self.critic_target = CriticNet(s_dim, a_dim)
        # create 2 optimizers for actor and critic
        self.actor_optimizer = torch.optim.Adam(self.actor_eval.parameters(), lr=LR_ACTOR)
        self.critic_optimizer = torch.optim.Adam(self.critic_eval.parameters(), lr=LR_CRITIC)
        # Define the loss function for critic network update
        self.loss_func = nn.MSELoss()
        
    def store_transition(self, s, a, r, s_): # how to store the episodic data to buffer
        # 将离散动作转换为one-hot编码
        a_onehot = np.zeros(self.a_dim)
        a_onehot[a] = 1
        transition = np.hstack((s, a_onehot, [r], s_))
        index = self.pointer % MEMORY_CAPACITY # replace the old data with new data
        self.memory[index, :] = transition
        self.pointer += 1

    def choose_action(self, s):
        s = torch.unsqueeze(torch.FloatTensor(s), 0)
        action_probs = self.actor_eval(s)[0].detach()
        # 从概率分布中采样动作
        action = torch.multinomial(action_probs, 1).item()
        return action

    def learn(self):
        # softly update the target networks   a.copy_(b)会把a改为b
        for target_param, eval_param in zip(self.actor_target.parameters(), self.actor_eval.parameters()):
            target_param.data.copy_((1 - TAU) * target_param.data + TAU * eval_param.data)

        for target_param, eval_param in zip(self.critic_target.parameters(), self.critic_eval.parameters()):
            target_param.data.copy_((1 - TAU) * target_param.data + TAU * eval_param.data)

        # sample from buffer a mini-batch data, 从self.memory随机抽batch_size行
        indices = np.random.choice(MEMORY_CAPACITY, size=BATCH_SIZE)
        batch_trans = self.memory[indices, :]
        # extract data from mini-batch of transitions including s, a, r, s_
        batch_s = torch.FloatTensor(batch_trans[:, :self.s_dim])
        batch_a = torch.FloatTensor(batch_trans[:, self.s_dim:self.s_dim + self.a_dim])
        batch_r = torch.FloatTensor(batch_trans[:, -self.s_dim - 1: -self.s_dim])
        batch_s_ = torch.FloatTensor(batch_trans[:, -self.s_dim:])
        # make action and evaluate its action values
        a = self.actor_eval(batch_s)
        q = self.critic_eval(batch_s, a)
        actor_loss = -torch.mean(q)
        # optimize the loss of actor network
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # compute the target Q value using the information of next state
        a_target = self.actor_target(batch_s_)
        q_tmp = self.critic_target(batch_s_, a_target)
        q_target = batch_r + GAMMA * q_tmp  #discount
        # compute the current q value and the loss
        q_eval = self.critic_eval(batch_s, batch_a)
        td_error = self.loss_func(q_target, q_eval)
        # optimize the loss of critic network
        self.critic_optimizer.zero_grad()
        td_error.backward()
        self.critic_optimizer.step()

    def cutlearn(self):
        # softly update the target networks   a.copy_(b)会把a改为b
        for target_param, eval_param in zip(self.actor_target.parameters(), self.actor_eval.parameters()):
            target_param.data.copy_((1 - TAU) * target_param.data + TAU * eval_param.data)

        for target_param, eval_param in zip(self.critic_target.parameters(), self.critic_eval.parameters()):
            target_param.data.copy_((1 - TAU) * target_param.data + TAU * eval_param.data)

        # sample from buffer a mini-batch data, 从self.memory随机抽batch_size行
        indices = np.random.choice(MEMORY_CAPACITY, size=BATCH_SIZE)
        batch_trans = self.memory[indices, :]
        # extract data from mini-batch of transitions including s, a, r, s_
        batch_s = torch.FloatTensor(batch_trans[:, :self.s_dim])
        batch_a = torch.FloatTensor(batch_trans[:, self.s_dim:self.s_dim + self.a_dim])
        batch_r = torch.FloatTensor(batch_trans[:, -self.s_dim - 1: -self.s_dim])
        batch_s_ = torch.FloatTensor(batch_trans[:, -self.s_dim:])
        # make action and evaluate its action values
        a = self.actor_eval(batch_s)
        q = self.critic_eval(batch_s, a)
        actor_loss = -torch.mean(q) / 10000000
        imitation_loss = F.mse_loss(a, batch_a)
        actor_loss = actor_loss + imitation_loss
    

        # optimize the loss of actor network
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # compute the target Q value using the information of next state
        a_target = self.actor_target(batch_s_)
        q_tmp = self.critic_target(batch_s_, a_target)
        q_target = batch_r + GAMMA * q_tmp  #discount to current
        # compute the current q value and the loss
        q_eval = self.critic_eval(batch_s, batch_a)
        td_error = self.loss_func(q_target, q_eval)
        # optimize the loss of critic network
        self.critic_optimizer.zero_grad()
        td_error.backward()
        self.critic_optimizer.step()
        