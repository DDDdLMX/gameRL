import torch
import torch.nn as nn
from DQNreplayer import prioritizedReplayer
# from DQNreplayer import replayer
from DQNnet import DQN_net
import numpy as np

device = torch.device("cpu")

class DQN(nn.Module):
    def __init__(self, env):
        super(DQN, self).__init__()
        self.replayer_start_size = 2000
        # self.replayer = replayer(capacity=self.replayer_start_size)
        self.replayer = prioritizedReplayer(capacity=self.replayer_start_size) #PER

        self.action_n = env.action_space.n
        self.state_dim = len(env.observation_space.nvec)
        self.n_latent_var = 64
        self.upon_times = 20
        self.gamma = 0.99
        self.e_net = DQN_net(self.state_dim,self.action_n,self.n_latent_var)
        self.t_net = DQN_net(self.state_dim,self.action_n,self.n_latent_var)

        self.learn_step = 0
        self.max_learn_step = 650000
        self.epsilon = 1.
        self.start_learn = False
        self.mse = nn.MSELoss()
        self.opt = torch.optim.RMSprop(self.e_net.parameters(), lr=0.0005)

    def decide(self,state,step):
        if self.start_learn == False: #前replayer_start_size/2步随机选择
            action = np.random.randint(0, self.action_n)
            return action
        else:
            if self.epsilon > 0.1:
                self.epsilon -= 0.0000053
                # self.epsilon -= 0.000053
                # self.epsilon -= 0.05
                # self.epsilon *= 0.995
        if step < 2:
            #每局前五步随机选择，中间30万，
            #以一定概率（1-epsilon）通过神经网络选择，
            # 最后30万次以0.99概率通过神经网络选择
            action = np.random.randint(0, self.action_n)
        elif np.random.random() < max(self.epsilon, 0.0005):
            action = np.random.randint(0,self.action_n)
        else:
            state = (state - state.mean()) / (state.std() + 1e-8) 
            y = torch.Tensor(state).float().unsqueeze(0)
            y = y.to(device)
            x = self.e_net(y).detach()
            action = torch.argmax(x).data.item()
        return action

    # def learn(self):
    #     sample_n = 32
    #     states, actions, rewards, next_states, dones = self.replayer.sample(size=sample_n)
    #     rewards = torch.Tensor(np.clip(rewards, -1, 1)).unsqueeze(1).to(device)
    #     # rewards = torch.Tensor(rewards).unsqueeze(1).to(device) / 50
    #     states = torch.Tensor(states).to(device)
    #     next_states = torch.Tensor(next_states).to(device)
    #     actions = torch.Tensor(actions).long().unsqueeze(1).to(device)
    #     dones = torch.Tensor(dones).unsqueeze(1).to(device)

    #     #q, q_next 最大的Q值
    #     q = self.e_net(states).gather(1, actions)

    #     #DQN
    #     #q_next = self.t_net(next_states).detach().max(1)[0].reshape(sample_n, 1) #直接选择最大的Q值

    #     # Double DQN
    #     next_actions = self.e_net(next_states).detach().argmax(1).unsqueeze(1) #e_net最大Q值的index
    #     q_next = self.t_net(next_states).detach().gather(1, next_actions) #用index选择t_net对应的Q值
        
    #     tq = rewards + self.gamma * (1 - dones) * q_next
    #     loss = self.mse(q, tq)
    #     self.opt.zero_grad()
    #     loss.backward()
    #     self.opt.step()
    #     self.learn_step += 1
    #     if self.learn_step % (self.upon_times * 5) == 0:
    #         self.t_net.load_state_dict(self.e_net.state_dict()) #t_net=e_net
    #     # a_r = torch.mean(rewards, 0).item()  #用来查看效果
    #     # if self.learn_step % 100 == 0:  #用来查看效果
    #     #     loss_record = loss.item()
    #     return loss

    def learn(self):
        sample_n = 32
        #PER, 线性增加beta
        current_step = self.learn_step
        total_steps = self.max_learn_step 
        beta = min(1.0, 0.4 + (1.0 - 0.4) * current_step / total_steps)
        states, actions, rewards, next_states, dones, indices, weights = self.replayer.sample(size=sample_n, beta=beta)
        rewards = torch.Tensor(np.clip(rewards, -5, 5)).unsqueeze(1).to(device)
        states = torch.Tensor(states).to(device)
        next_states = torch.Tensor(next_states).to(device)
        actions = torch.Tensor(actions).long().unsqueeze(1).to(device)
        dones = torch.Tensor(dones).unsqueeze(1).to(device)
        weights = torch.tensor(weights, dtype=torch.float32).to(device) #PER

        #q, q_next 最大的Q值
        q = self.e_net(states).gather(1, actions)

        #DQN
        #q_next = self.t_net(next_states).detach().max(1)[0].reshape(sample_n, 1) #直接选择最大的Q值

        # Double DQN
        next_actions = self.e_net(next_states).detach().argmax(1).unsqueeze(1) #e_net最大Q值的index
        q_next = self.t_net(next_states).detach().gather(1, next_actions) #用index选择t_net对应的Q值
        
        tq = rewards + self.gamma * (1 - dones) * q_next
        td_errors = torch.abs(q - tq).detach().to(device).numpy().squeeze() #PER
        self.replayer.update_priorities(indices, td_errors) #PER

        loss_per_sample = (q - tq).pow(2).squeeze() #PER
        loss = (weights * loss_per_sample).mean() #PER
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.learn_step += 1
        if self.learn_step % (self.upon_times * 5) == 0:
            self.t_net.load_state_dict(self.e_net.state_dict()) #t_net=e_net
        # a_r = torch.mean(rewards, 0).item()  #用来查看效果
        # if self.learn_step % 100 == 0:  #用来查看效果
        #     loss_record = loss.item()
        return loss
