import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as D

device = 'cpu'

class CNNActorCritic(nn.Module):
    def __init__(self, input_channels, action_dim):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),  
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),              
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten()                                      
        )

        self.flat_dim = 64

        # Actor
        self.action_layer = nn.Sequential(
            nn.Linear(self.flat_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )

        # Critic
        self.value_layer = nn.Sequential(
            nn.Linear(self.flat_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        features = self.cnn(x)
        probs = self.action_layer(features)
        value = self.value_layer(features)
        return probs, value

    def act(self, state, memory):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            probs, _ = self.forward(state)
        dist = D.Categorical(probs)
        action = dist.sample()

        # detach
        memory.states.append(state.squeeze(0).detach())  # detach 避免存整个计算图
        memory.actions.append(action.detach())           # 可选
        memory.logprobs.append(dist.log_prob(action).detach())  # detach log_prob
        return action.item()


    def evaluate(self, states, actions):
        # states: (batch, C, 7, 7)
        probs, values = self.forward(states)
        dist = D.Categorical(probs)

        action_logprobs = dist.log_prob(actions)
        dist_entropy = dist.entropy()
        return action_logprobs, values.squeeze(-1), dist_entropy