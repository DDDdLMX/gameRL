import pandas as pd
import numpy as np

# 经验池
class replayer:
    def __init__(self, capacity):
        # (S,A,R,S)
        self.memory = pd.DataFrame(index=range(capacity), columns=['observation', 'action', 'reward', 'next_observation', 'done'])
        self.i = 0
        self.count = 0
        self.capacity = capacity

    def store(self,*args):
        self.memory.loc[self.i] = args
        self.i = (self.i + 1)%self.capacity
        self.count = min(self.count+1, self.capacity)
        
    def sample(self, size):
        indics = np.random.choice(self.count, size=size) #不用Capacity, 可能是空
        return tuple(np.stack(self.memory.loc[indics,field]) for field in self.memory.columns)


class prioritizedReplayer:
    def __init__(self, capacity, alpha=0.3, epsilon=1e-5):
        self.capacity = capacity
        self.alpha = alpha  # 控制优先级影响程度
        self.epsilon = epsilon  # 避免概率为0
        self.memory = pd.DataFrame(index=range(capacity), columns=['observation', 'action', 'reward', 'next_observation', 'done'])
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.i = 0
        self.count = 0

    def store(self, *args):
        self.memory.loc[self.i] = args
        # 用最大 priority 替新样本，确保新样本能被采到
        max_prio = self.priorities.max() if self.count > 0 else 1.0
        self.priorities[self.i] = max_prio
        self.i = (self.i + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)

    def sample(self, size, beta=1):
        if self.count == 0:
            raise ValueError("No samples in buffer.")

        # 优先级概率分布
        scaled_prios = self.priorities[:self.count] ** self.alpha
        probs = scaled_prios / scaled_prios.sum()

        # 按概率采样 index
        indices = np.random.choice(self.count, size=size, p=probs)

        # 重要性采样权重
        total = self.count
        weights = (total * probs[indices]) ** (-beta)
        weights /= weights.max()  # normalize

        # 返回样本 + indices + weights
        samples = tuple(np.stack(self.memory.loc[indices, field]) for field in self.memory.columns)
        return *samples, indices, weights

    def update_priorities(self, indices, td_errors):
        for idx, err in zip(indices, td_errors):
            self.priorities[idx] = abs(err) + self.epsilon

    # α 越大，训练更关注“学得最差”的样本（TD误差大）；α 越小，采样更均匀。
    # β 越大，训练越“公平”，对被高频采样的样本降低权重，防止过拟合；β 越小，训练更“激进”，更快收敛但可能有偏。
    # td_error越大，被采样的概率越高