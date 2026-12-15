import torch
import torch.nn as nn
import numpy as np

device = torch.device("cpu")

# Q-Network
class DQN_net(nn.Module):
    def __init__(self, state_dim, action_dim,n_latent_var):
        super(DQN_net, self).__init__()
        self.mlp = nn.Sequential(
                        nn.Linear(state_dim, n_latent_var),
                        nn.LayerNorm(n_latent_var),
                        nn.ReLU(),
                        nn.Linear(n_latent_var, n_latent_var),
                        nn.LayerNorm(n_latent_var),
                        nn.ReLU(),
                        nn.Linear(n_latent_var, action_dim),
        )

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float().to(device)
        else:
            x = x.float().to(device)
        q_values = self.mlp(x)
        return q_values