import torch
import torch.nn as nn
from torch.distributions import Categorical
from SpatialAttention import SimpleSpatialAttention, WeightedSpatialAttention, ConvolutionalSpatialAttention, LocalSpatialAttention, AdaptiveSpatialAttention


device = 'cpu'

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, n_latent_var, padding_size, attention_type='spatial'):
        self.padding_size = padding_size
        self.attention_type = attention_type
        padding = (1+padding_size*2)**2
        super(ActorCritic, self).__init__()
        
        # 空间注意力模块
        if attention_type == 'simple':
            self.spatial_attention = SimpleSpatialAttention(state_dim, padding_size)
        elif attention_type == 'local':
            self.spatial_attention = LocalSpatialAttention(state_dim, padding_size)
        elif attention_type == 'adaptive':
            self.spatial_attention = AdaptiveSpatialAttention(state_dim, padding_size)
        elif attention_type == 'weighted':
            self.spatial_attention = WeightedSpatialAttention(state_dim, padding_size)
        elif attention_type == 'convolutional':
            self.spatial_attention = ConvolutionalSpatialAttention(state_dim, padding_size)
        else:
            self.spatial_attention = None
        
        # actor
        if self.spatial_attention is not None:
            # 使用空间注意力
            self.action_layer = nn.Sequential(
                                    nn.Linear(padding, n_latent_var),
                                    nn.LayerNorm(n_latent_var),
                                    nn.SiLU(),
                                    ResidualBlock(n_latent_var),
                                    ResidualBlock(n_latent_var),
                                    nn.Linear(n_latent_var, n_latent_var),
                                    nn.LayerNorm(n_latent_var),
                                    nn.SiLU(),
                                    ResidualBlock(n_latent_var),
                                    ResidualBlock(n_latent_var),
                                    nn.Linear(n_latent_var, action_dim),
                                    nn.Softmax(dim=-1)
                                    )
            # critic
            self.value_layer = nn.Sequential(
                    nn.Linear(padding, n_latent_var),
                    nn.LayerNorm(n_latent_var),
                    nn.SiLU(),
                    ResidualBlock(n_latent_var),
                    ResidualBlock(n_latent_var),
                    nn.Linear(n_latent_var, n_latent_var),
                    nn.LayerNorm(n_latent_var),
                    nn.SiLU(),
                    ResidualBlock(n_latent_var),
                    ResidualBlock(n_latent_var),
                    nn.Linear(n_latent_var, 1)
                    )
        else:
            # 原始方式（不使用空间注意力）
            self.action_layer = nn.Sequential(
                                    nn.Linear(state_dim, n_latent_var),
                                    nn.LayerNorm(n_latent_var),
                                    nn.SiLU(),
                                    ResidualBlock(n_latent_var),
                                    ResidualBlock(n_latent_var),

                                    nn.Linear(n_latent_var, n_latent_var),
                                    nn.LayerNorm(n_latent_var),
                                    nn.SiLU(),
                                    ResidualBlock(n_latent_var),
                                    ResidualBlock(n_latent_var),

                                    nn.Linear(n_latent_var, n_latent_var),
                                    nn.LayerNorm(n_latent_var),
                                    nn.SiLU(),
                                    ResidualBlock(n_latent_var),
                                    ResidualBlock(n_latent_var),

                                    nn.Linear(n_latent_var, n_latent_var),
                                    nn.LayerNorm(n_latent_var),
                                    nn.SiLU(),
                                    ResidualBlock(n_latent_var),
                                    ResidualBlock(n_latent_var),

                                    nn.Linear(n_latent_var, action_dim),
                                    nn.Softmax(dim=-1)
                                    )
            # critic
            self.value_layer = nn.Sequential(
                    nn.Linear(state_dim, n_latent_var),
                    nn.LayerNorm(n_latent_var),
                    nn.SiLU(),
                    ResidualBlock(n_latent_var),
                    ResidualBlock(n_latent_var),
                    nn.Linear(n_latent_var, n_latent_var),
                    nn.LayerNorm(n_latent_var),
                    nn.SiLU(),
                    ResidualBlock(n_latent_var),
                    ResidualBlock(n_latent_var),

                    nn.Linear(n_latent_var, n_latent_var),
                    nn.LayerNorm(n_latent_var),
                    nn.SiLU(),
                    ResidualBlock(n_latent_var),
                    ResidualBlock(n_latent_var),

                    nn.Linear(n_latent_var, n_latent_var),
                    nn.LayerNorm(n_latent_var),
                    nn.SiLU(),
                    ResidualBlock(n_latent_var),
                    ResidualBlock(n_latent_var),
                    
                    nn.Linear(n_latent_var, 1)
                    )


    def forward(self):
        # 如果这个方法没有被子类重写，但是调用了，就会报错
        raise NotImplementedError
    
    def act(self, state, memory):
        state = torch.from_numpy(state).float().to(device)
        
        # 使用空间注意力处理状态
        if self.spatial_attention is not None:
            # 添加batch维度
            if state.dim() == 1:
                state = state.unsqueeze(0)
                padded_state = self.spatial_attention(state)
            if padded_state.shape[0] == 1:
                padded_state = padded_state.squeeze(0)
        else:
            padded_state = state
            
        action_probs = self.action_layer(padded_state)
        dist = Categorical(action_probs)
        action = dist.sample()
        memory.states.append(padded_state)
        memory.actions.append(action)
        memory.logprobs.append(dist.log_prob(action))

        return action.item()
    
    def actCut(self, state, memory):
        state = torch.from_numpy(state).float().to(device)
        
        # 使用空间注意力处理状态
        if self.spatial_attention is not None:
            # 添加batch维度
            if state.dim() == 1:
                state = state.unsqueeze(0)
            padded_state = self.spatial_attention(state)
            if padded_state.shape[0] == 1:
                padded_state = padded_state.squeeze(0)
        else:
            padded_state = state
            
        action_probs = self.action_layer(padded_state)
        dist = Categorical(action_probs)
        action = dist.sample()

        memory.states.append(padded_state)
        memory.actions.append(action)
        memory.logprobs.append(dist.log_prob(action))

        return action.item(), action_probs


    def evaluate(self, state, action):
        action_probs = self.action_layer(state)
        dist = Categorical(action_probs)
        dist_entropy = dist.entropy()

        action_logprobs = dist.log_prob(action)
        
        state_value = self.value_layer(state)

        return action_logprobs, torch.squeeze(state_value), dist_entropy


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(x + self.net(x))


