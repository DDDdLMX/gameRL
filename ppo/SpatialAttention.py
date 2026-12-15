import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleSpatialAttention(nn.Module):
    def __init__(self, state_dim, padding_size):
        super().__init__()
        self.state_dim = state_dim
        self.padding_size = padding_size
        self.padding_dim = (1 + padding_size * 2) ** 2
        
        # 简单的注意力网络
        self.attention_net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, self.padding_dim),
            nn.Softmax(dim=-1)
        )
        
        # 特征映射网络
        self.feature_mapper = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, self.padding_dim)
        )
    
    def forward(self, state):
        # 计算注意力权重
        attention_weights = self.attention_net(state)  # [batch_size, padding_dim]
        
        # 提取特征
        features = self.feature_mapper(state)  # [batch_size, padding_dim]
        
        # 应用注意力权重
        output = features * attention_weights
        
        return output

class LocalSpatialAttention(nn.Module):
    """
    最终版本的局部空间注意力
    """
    def __init__(self, state_dim, padding_size):
        super().__init__()
        self.state_dim = state_dim
        self.padding_size = padding_size
        self.padding_dim = (1 + padding_size * 2) ** 2
        
        # 玩家位置编码器
        self.player_encoder = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )
        
        # 全局状态编码器
        self.global_encoder = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )
        
        # 注意力计算网络
        self.attention_net = nn.Sequential(
            nn.Linear(128, 64),  # 128 = 64(player) + 64(global)
            nn.ReLU(),
            nn.Linear(64, self.padding_dim),
            nn.Softmax(dim=-1)
        )
        
        # 输出映射网络
        self.output_net = nn.Sequential(
            nn.Linear(state_dim + self.padding_dim, 256),
            nn.ReLU(),
            nn.Linear(256, self.padding_dim)
        )
    
    def forward(self, state):
        """
        Args:
            state: 全局状态 [batch_size, state_dim]
        Returns:
            padded_state: 玩家周围的padding状态 [batch_size, padding_dim]
        """
        # 编码玩家信息
        player_features = self.player_encoder(state)
        
        # 编码全局信息
        global_features = self.global_encoder(state)
        
        # 计算注意力权重
        combined_features = torch.cat([player_features, global_features], dim=1)
        attention_weights = self.attention_net(combined_features)
        
        # 生成局部特征 - 修复维度不匹配问题
        # 将attention_weights扩展到与state相同的维度
        attention_expanded = attention_weights.unsqueeze(1).expand(-1, self.state_dim)
        local_features = state * attention_expanded
        
        # 组合全局和局部特征
        combined = torch.cat([state, local_features], dim=1)
        output = self.output_net(combined)
        
        return output

class AdaptiveSpatialAttention(nn.Module):
    def __init__(self, state_dim, padding_size):
        super().__init__()
        self.state_dim = state_dim
        self.padding_size = padding_size
        self.padding_dim = (1 + padding_size * 2) ** 2
        
        # 放大或缩小padding区域的重要性
        self.padding_predictor = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # 空间注意力网络
        self.spatial_attention = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, self.padding_dim),
            nn.Softmax(dim=-1)
        )
        
        # 特征映射网络
        self.feature_mapper = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, self.padding_dim)
        )
    
    def forward(self, state):
        # 预测动态padding权重
        padding_weight = self.padding_predictor(state)
        
        # 计算空间注意力
        spatial_weights = self.spatial_attention(state)
        
        # 提取特征
        features = self.feature_mapper(state)
        
        # 组合注意力权重
        combined_weights = spatial_weights * padding_weight
        
        # 生成最终输出
        output = features * combined_weights
        
        return output

class WeightedSpatialAttention(nn.Module):
    def __init__(self, state_dim, padding_size):
        super().__init__()
        self.state_dim = state_dim
        self.padding_size = padding_size
        self.padding_dim = (1 + padding_size * 2) ** 2
        
        # 权重矩阵：将state_dim映射到padding_dim
        self.weight_matrix = nn.Linear(state_dim, self.padding_dim)
        
        # 注意力权重
        self.attention_weights = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, self.padding_dim),
            nn.Sigmoid()
        )
    
    def forward(self, state):
        # 直接映射
        mapped_features = self.weight_matrix(state)  # [batch_size, padding_dim]
        
        # 注意力权重
        attention = self.attention_weights(state)  # [batch_size, padding_dim]
        
        # 应用注意力
        output = mapped_features * attention
        
        return output

class ConvolutionalSpatialAttention(nn.Module):
    def __init__(self, state_dim, padding_size, grid_size=8):
        super().__init__()
        self.state_dim = state_dim
        self.padding_size = padding_size
        self.padding_dim = (1 + padding_size * 2) ** 2
        self.grid_size = grid_size
        
        # 将状态重塑为网格
        self.state_to_grid = nn.Linear(state_dim, grid_size * grid_size)
        
        # 卷积层提取空间特征
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # 输出映射
        self.output_mapper = nn.Linear(32, self.padding_dim)
    
    def forward(self, state):
        batch_size = state.shape[0]
        
        # 将状态转换为网格
        grid = self.state_to_grid(state)  # [batch_size, grid_size*grid_size]
        grid = grid.view(batch_size, 1, self.grid_size, self.grid_size)  # [batch_size, 1, grid_size, grid_size]
        
        # 卷积特征提取
        conv_features = self.conv_layers(grid)  # [batch_size, 32, 1, 1]
        conv_features = conv_features.squeeze(-1).squeeze(-1)  # [batch_size, 32]
        
        # 映射到padding维度
        output = self.output_mapper(conv_features)  # [batch_size, padding_dim]
        
        return output
