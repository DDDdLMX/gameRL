import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bomb import BombEscapeEnv
from memory import Memory
from ppo import PPO
from rnd import RNDModel
import torch
import numpy as np
from torch.distributions import Categorical
if not hasattr(np, 'bool8'):
    np.bool8 = np.bool_
import imageio

from plotGraph import plotGraph
from log import create_dir

DIR = './ppo/logs/attention/'
device = 'cpu'

############## Hyperparameters ##############
env_name = "bombEscape_attention"
render = False
plot = True
save_gif = True
solved_reward = 2000
log_interval = 50
max_episodes = 10000
max_timesteps = 350
n_latent_var = 128
update_timestep = 100
lr = 0.0001
betas = (0.9, 0.999)
gamma = 0.99
K_epochs = 10
eps_clip = 0.2
random_seed = 123
default = True

# 空间注意力参数
padding_size = 1
attention_type = 'weighted' # 可选: 'spatial', 'local', 'adaptive', 'weighted', 'convolutional', None
#############################################

def main_with_attention():
    if not default:
        train_episode = int(input("输入要训练多少局: "))
        grid_size = int(input("输入网格大小: "))
        num_bombs = int(input("输入炸弹数量: "))
        bomb_move = float(input("输入炸弹移动概率: "))
        env = BombEscapeEnv(grid_size=grid_size, num_bombs=num_bombs, bomb_move=bomb_move)
    else:
        env = BombEscapeEnv()
        train_episode = max_episodes
    
    global DIR
    DIR = create_dir(DIR)
    state_dim = len(env.observation_space.nvec)
    action_dim = env.action_space.n

    if random_seed:
        torch.manual_seed(random_seed)
        env.reset()

    memory = Memory()
    
    # 使用空间注意力的PPO
    ppo = PPO(state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip, padding_size,attention_type)
    rnd = RNDModel(state_dim).to(device)
    intrinsic_reward_coef = 0.05
    
    print(f"使用空间注意力类型: {attention_type}")


    # 记录变量
    running_reward = 0
    avg_length = 0
    timestep = 0
    reward_log = []
    success_log = []
    success_count = 0
    grid_size = env.grid_size
    heatmap = np.zeros((grid_size, grid_size))
    episode_num = 0

    # 训练循环
    for i_episode in range(1, train_episode + 1):
        state, _ = env.reset()
        frames = []
        if save_gif and i_episode%1000==0:
            frame=env.render()
            frames.append(frame)
        
        for t in range(max_timesteps):
            timestep += 1

            # 运行策略
            action = ppo.policy_old.act(state, memory)
            state, reward, done, truncated, _ = env.step(action)

            # 记录到heatmap
            x, y = env.player_pos
            heatmap[x, y] += 1

            if save_gif and i_episode%1000==0:
                frame=env.render()
                frames.append(frame)

            # 计算内在奖励（RND）
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            intrinsic_reward = rnd(state_tensor).item()
            reward += intrinsic_reward_coef * intrinsic_reward

            memory.rewards.append(reward)
            memory.is_terminals.append(done)

            # 更新策略
            if timestep % update_timestep == 0:
                ppo.update(memory)
                memory.clear_memory()
                timestep = 0

            running_reward += reward
            avg_length += 1

            if done:
                episode_num += 1
                if env.player_pos == env.goal_pos:
                    success_count += 1
                break

        


        # 打印进度
        if i_episode % log_interval == 0:
            avg_length = int(avg_length / log_interval)
            running_reward = int((running_reward / log_interval))
            running_success = int((success_count*100/(episode_num+1)))
            reward_log.append(running_reward)
            success_log.append(running_success)
            print('Episode {} \t avg length: {} \t reward: {} \t  ✅ 成功率: {:.2f}%'.format(
                i_episode, avg_length, running_reward, running_success
            ))
            running_reward = 0
            success_count=0
            avg_length = 0
            episode_num=0
            
        # 保存模型
        if i_episode % 2000 == 0:
            torch.save(ppo.policy.state_dict(), f'{DIR}PPO_attention_{attention_type}.pth')

        # 检查是否达到目标
        if running_reward > solved_reward:
            print("########## Solved! ##########")
            torch.save(ppo.policy.state_dict(), f'{DIR}PPO_attention_{attention_type}_solved.pth')
            break

        if save_gif and i_episode%1000==0:
            gif_filename = f"{DIR}ppo_{attention_type}_ep{i_episode}.gif"
            frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
            imageio.mimsave(gif_filename, frames_cleaned, fps=3)
            print(f"✅ GIF saved: {gif_filename}")

    if plot:
        plotGraph(reward_log, success_log, heatmap, log_interval, DIR, f'ppo_attention_{attention_type}')
    
    test_with_attention(env, directory=DIR, attention_type=attention_type)

def test_with_attention(env=BombEscapeEnv(), directory='', attention_type='spatial'):
    """
    使用空间注意力的测试函数
    """
    state_dim = len(env.observation_space.nvec)
    action_dim = env.action_space.n

    n_episodes = 3
    max_timesteps = 300
    render = True
    save_gif = False

    filename = f"PPO_attention_{attention_type}.pth"

    memory = Memory()
    ppo = PPO(
        state_dim=state_dim, 
        action_dim=action_dim, 
        n_latent_var=n_latent_var, 
        lr=lr, 
        betas=betas, 
        gamma=gamma, 
        K_epochs=K_epochs, 
        eps_clip=eps_clip, 
        padding_size=padding_size,
        attention_type=attention_type
    )
    
    ppo.policy_old.load_state_dict(torch.load(directory + filename))

    for ep in range(1, n_episodes + 1):
        ep_reward = 0
        state, _ = env.reset()
        frames = []
        stepCount = 0
        frame = env.render()
        frames.append(frame)
        
        for t in range(max_timesteps):
            action = ppo.policy_old.act(state, memory)
            state, reward, done, truncated, _ = env.step(action)
            ep_reward += reward
            stepCount += 1
            frame = env.render()
            frames.append(frame)
            if done:
                break

        print('Episode: {}\tReward: {}\tStep: {}'.format(ep, int(ep_reward), stepCount))
        gif_filename = f"{directory}ppo_attention_{attention_type}_ep{ep}.gif"
        frames_cleaned = [np.squeeze(f) for f in frames]
        imageio.mimsave(gif_filename, frames_cleaned, fps=3)
        print(f"✅ GIF saved: {gif_filename}")
        ep_reward = 0
        env.close()

def compare_attention_types():
    """
    比较不同注意力类型的性能
    """
    attention_types = ['spatial', 'local', 'adaptive', 'simple', 'weighted', 'convolutional', None]
    results = {}
    
    for attn_type in attention_types:
        print(f"\n=== 测试注意力类型: {attn_type} ===")
        
        # 创建环境
        env = BombEscapeEnv()
        state_dim = len(env.observation_space.nvec)
        action_dim = env.action_space.n
        
        # 创建PPO实例
        ppo = PPO(
            state_dim=state_dim, 
            action_dim=action_dim, 
            n_latent_var=n_latent_var, 
            lr=lr, 
            betas=betas, 
            gamma=gamma, 
            K_epochs=K_epochs, 
            eps_clip=eps_clip, 
            padding_size=padding_size,
            attention_type=attn_type
        )
        
        # 简单测试
        memory = Memory()
        total_reward = 0
        success_count = 0
        
        for ep in range(10):  # 测试10个episode
            state, _ = env.reset()
            ep_reward = 0
            
            for t in range(100):  # 最多100步
                action = ppo.policy_old.act(state, memory)
                state, reward, done, truncated, _ = env.step(action)
                ep_reward += reward
                
                if done:
                    if reward > 0:
                        success_count += 1
                    break
            
            total_reward += ep_reward
        
        avg_reward = total_reward / 10
        success_rate = success_count / 10
        
        results[attn_type] = {
            'avg_reward': avg_reward,
            'success_rate': success_rate
        }
        
        print(f"平均奖励: {avg_reward:.2f}")
        print(f"成功率: {success_rate:.2f}")
    
    # 打印比较结果
    print("\n=== 注意力类型性能比较 ===")
    for attn_type, result in results.items():
        print(f"{attn_type}: 平均奖励={result['avg_reward']:.2f}, 成功率={result['success_rate']:.2f}")
    
    return results

if __name__ == "__main__":
    # 运行主训练函数
    main_with_attention()
    
    # 可选：比较不同注意力类型
    # compare_attention_types()
