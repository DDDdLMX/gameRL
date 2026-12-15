import torch
import torch.nn as nn

device = 'cpu'

class RNDModel(nn.Module):
    def __init__(self, state_dim, output_dim=128):
        super(RNDModel, self).__init__()
        self.target = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
        self.predictor = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

        # target不参与训练
        for param in self.target.parameters():
            param.requires_grad = False

        self.mse = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=1e-4)

    def forward(self, state):
        """输入：state (tensor)，输出：预测误差作为 intrinsic reward"""
        with torch.no_grad():
            target_feature = self.target(state)

        pred_feature = self.predictor(state)
        intrinsic_reward = (target_feature - pred_feature).pow(2).mean(dim=1)
        return intrinsic_reward

    def update(self, state_batch):
        """训练 predictor 去模仿 target"""
        with torch.no_grad():
            target_feature = self.target(state_batch)

        pred_feature = self.predictor(state_batch)
        loss = self.mse(pred_feature, target_feature)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
