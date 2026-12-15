## ppo可行性很高

    1. 3x3, 1, 0.5
    2. 用cut跑1万局, 顺便收集数据训练网络
    3. 这个网络的效果跟用cut跑差不多, 比不用cut的数据直接训练的网络好很多


## ppo
### 采取:
+ update_timestep 100-500b
+ 每局最多350步
+ planB+GAE+RND+resnet+SiLU
### 行不通:
+ 最基本惩罚,30,50,0.1,5万次
+ 最基本惩罚+RND
+ 熵系数为0.5
+ 30,-50其余都在1之内
+ reward +=  self._manhattan(bomb) / self.num_bombs
+ if dist < 2: reward -= 0.1
+ 连着训练好像没用, 可能是迁移网络的方法不好
+ reward=10 or reward=-pow(curr_dist - 7,2)
+ reward = -pow(math.e, curr_dist)
+ if self.player_pos[0] == self.player_pos[1]:reward += 10/curr_dist
+ 100或reward = -5 * max(curr_dist,5) & 每局最多1400/350步, 7x7, 5, 1 效果并不好
随机在一些位置加分


## dqn
### 采取:
+ 奖励惩罚planB, 不限制在1之内
+ replayerSize为2000
+ epsilon不能小于0.1
+ epsilon减0.0000053
+ uponTimes为20
+ 每局最多70step
### 行不通:
+ rewards = torch.Tensor(rewards).unsqueeze(1).to(device) / 10 
+ rewards = torch.Tensor(rewards).unsqueeze(1).to(device) / 5 
+ rewards = torch.Tensor(np.clip(rewards, -5, 5)).unsqueeze(1).to(device) 
+ 最基本惩罚, 但rewrds除以10
+ 最基本惩罚, 但rewrds除以50
+ 只有最基本的奖励惩罚, 但epsilon保持0.5
+ 所有奖励惩罚都在1之内, 但epsilon保持0.7
+ epsilon每次learn都减0.05
+ epsilon每次learn都减0.005
+ epsilon减0.0000053, 且最低为0.05,每局最多300step, 最基本奖励惩罚
+ -0.0000053,20,doubleDQN,最基本惩罚



## ddpg (通过 one-hot 编码和概率分布采样，在离散动作上实现DDPG常用做法)
### 采取:
+ 3局学一次, 比5局学一次好
+ planB好于planA
### 行不通:
+ 所有奖励惩罚都在1之内没有planB好
+ 最基本惩罚,30,50,0.1
+ var变大并不会改变成功率一直为0的发生


## cnn+ppo
+ 7x7, 1个炸弹效果也一般


## 总体:
+ planA: 30  -10  -0.1  *0.5  10  3
+ planB: 30  -50  -0.1  *2  5(no int)  0.1
+ 与炸弹距离和探索注释掉: ddpg效果远好于ppo
