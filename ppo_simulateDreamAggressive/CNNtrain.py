import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bomb import BombEscapeEnv
from CNNmemory import Memory
from CNNppo import PPO
import torch
import numpy as np
if not hasattr(np, 'bool8'):
    np.bool8 = np.bool_
import imageio

from plotGraph import plotGraph
from log import create_dir
DIR = './ppo_simulateDreamAggressive/logs/'
DIR = create_dir(DIR)

grid_size = 50
num_bombs = 25
bomb_move = 0.5
load_net = False

def main():
    ############## Hyperparameters ##############
    env_name="cnnBombEscape"
    env = BombEscapeEnv(grid_size=grid_size,num_bombs=num_bombs,bomb_move=0.5)

    state_dim = len(env.observation_space.nvec)  # 等于 12
    action_dim = env.action_space.n
    # creating environment
    render = False
    plot=True
    solved_reward = 2000         # stop training if avg_reward > solved_reward
    log_interval = 50           # print avg reward in the interval
    max_episodes = 50000        # max training episodes
    max_timesteps = 1500         # max timesteps in one episode
    n_latent_var = 64           # number of variables in hidden layer
    update_timestep = 512     # update policy every n timesteps
    lr = 0.0003
    betas = (0.9, 0.999)
    gamma = 0.99                # discount factor
    K_epochs = 4                # update policy for K epochs
    eps_clip = 0.2             # clip parameter for PPO
    random_seed = 123
    #############################################

    if random_seed:
        torch.manual_seed(random_seed)
        env.reset()

    memory = Memory()
    ppo = PPO(input_channels=4, action_dim=action_dim, n_latent_var=n_latent_var, lr=lr, betas=betas, gamma=gamma, K_epochs=K_epochs, eps_clip=eps_clip)

    if load_net:
        ppo.policy.load_state_dict(torch.load('./ppo_simulateDreamAggressive/logs/test/PPO_cnnBombEscape_0.0003.pth'))
        ppo.policy_old.load_state_dict(torch.load('./ppo_simulateDreamAggressive/logs/test/PPO_cnnBombEscape_0.0003.pth'))
    # logging variables
    running_reward = 0
    avg_length = 0
    timestep = 0

    reward_log = []
    success_log = []
    success_count=0
    heatmap = np.zeros((grid_size, grid_size))
    episode_num=0
    in_bomb = 0

    def _train():
        nonlocal timestep,heatmap,memory,avg_length,running_reward,success_count,episode_num,in_bomb
        state, _ = env.reset()
        state = encode_state(env.player_pos, env.goal_pos, env.bombs, env.visited_map)
        for t in range(max_timesteps):
            timestep += 1

            # Running policy_old:
            action = ppo.policy_old.act(state, memory)
            state, reward, done, truncated, _ = env.step(action)
            state = encode_state(env.player_pos, env.goal_pos, env.bombs, env.visited_map)

            #记录到heatmap
            x, y = env.player_pos
            heatmap[x, y] += 1

            # Saving reward and is_terminal:
            memory.rewards.append(reward)
            memory.is_terminals.append(done)
            
            # update if its time
            if timestep % update_timestep == 0:
                sleep_losses = ppo.update(memory)  # 现在返回sleep_losses
                memory.clear_memory()
                timestep = 0

            running_reward += reward

            if env.player_pos in env.bombs:
                in_bomb += 1
            if done:
                episode_num += 1
                if env.player_pos == env.goal_pos:
                    success_count += 1
                break

        avg_length += t

    # ========== 训练循环应该在这里，不在 _train 函数内部 ==========
    # training loop
    for i_episode in range(1, max_episodes+1):
        # if i_episode == 1000:
        #     env.close()
        #     env = BombEscapeEnv(num_bombs=2)
        # elif i_episode == 5000:
        #     env.close()
        #     env = BombEscapeEnv(num_bombs=5)    
        _train()
    
        print(env.player_pos)
        print(in_bomb)
        in_bomb = 0
        # logging
        if i_episode % log_interval == 0:
            avg_length = int(avg_length/log_interval)
            running_reward = int((running_reward/log_interval))
            running_success = int((success_count*100/(1+episode_num)))
            print(f"✅成功率: {running_success}%")
            reward_log.append(running_reward)
            success_log.append(running_success)
            success_count=0
            episode_num=0
            print('Episode {} \t avg length: {} \t reward: {}'.format(i_episode, avg_length, running_reward))
            running_reward = 0
            avg_length = 0
        if i_episode % 1000 == 0:
            torch.save(ppo.policy.state_dict(), '{}PPO_{}_{}.pth'.format(DIR,env_name,lr))

    env.close()
    if plot:
        plotGraph(reward_log, success_log, heatmap, log_interval,DIR,'cnnppo')


# def encode_state(player_pos, goal_pos, bombs, visited_map):
#     state = np.zeros((4, grid_size, grid_size), dtype=np.float32)
#     state[0, player_pos[0], player_pos[1]] = 1.0
#     state[1, goal_pos[0], goal_pos[1]] = 1.0
#     for bx, by in bombs:
#         state[2, bx, by] = 1.0
#     state[3] = visited_map.astype(np.float32)
#     return state  # shape: (4, grid_size, grid_size)

def encode_state(player_pos, goal_pos, bombs, visited_map, local_radius=10):
    """
    将输入编码为玩家周围局部局部网格状态
    local_radius: 玩家周围半径，厚度为 local_radius*2 + 1
    返回 shape: (4, 2*local_radius+1, 2*local_radius+1)
    """
    grid_size_x, grid_size_y = visited_map.shape
    sz = 2*local_radius + 1
    state = np.zeros((4, sz, sz), dtype=np.float32)

    px, py = player_pos

    # 计算局部区域在全局网格的位置
    x_min = max(px - local_radius, 0)
    x_max = min(px + local_radius + 1, grid_size_x)
    y_min = max(py - local_radius, 0)
    y_max = min(py + local_radius + 1, grid_size_y)

    # 计算局部区域在局部矩阵的位置
    lx_min = local_radius - (px - x_min)
    lx_max = lx_min + (x_max - x_min)
    ly_min = local_radius - (py - y_min)
    ly_max = ly_min + (y_max - y_min)

    # 玩家位置
    state[0, lx_min:lx_max, ly_min:ly_max] = 0  # 清空
    state[0, local_radius, local_radius] = 1.0  # 玩家在中心

    # 目标位置
    gx, gy = goal_pos
    if x_min <= gx < x_max and y_min <= gy < y_max:
        state[1, lx_min + (gx - x_min), ly_min + (gy - y_min)] = 1.0

    # 炸弹位置
    for bx, by in bombs:
        if x_min <= bx < x_max and y_min <= by < y_max:
            state[2, lx_min + (bx - x_min), ly_min + (by - y_min)] = 1.0

    # 已访问的格子
    local_visited = visited_map[x_min:x_max, y_min:y_max]
    state[3, lx_min:lx_max, ly_min:ly_max] = local_visited.astype(np.float32)

    return state  # shape: (4, 21, 21)


def test(env=BombEscapeEnv()):
    ############## Hyperparameters ##############
    env_name="cnnBombEscape"
    state_dim = len(env.observation_space.nvec)
    action_dim = env.action_space.n
    render = False
    max_timesteps = 200
    n_latent_var = 64          # number of variables in hidden layer
    lr = 0.0002
    betas = (0.9, 0.999)
    #gamma = 0.99                # discount factor
    gamma = 0.995
    # K_epochs = 4                # update policy for K epochs
    K_epochs = 6
    # eps_clip = 0.2              # clip parameter for PPO
    eps_clip = 0.2
    #############################################

    n_episodes = 3
    max_timesteps = 300
    render = True
    save_gif = False

    filename = "PPO_{}_0.0001.pth".format(env_name)
    directory = DIR

    memory = Memory()
    ppo = PPO(input_channels=4, action_dim=action_dim, n_latent_var=n_latent_var, lr=lr, betas=betas, gamma=gamma, K_epochs=K_epochs, eps_clip=eps_clip)

    ppo.policy_old.load_state_dict(torch.load(directory+filename))

    for ep in range(1, n_episodes+1):
        ep_reward = 0
        state,_ = env.reset()
        state = encode_state(env.player_pos, env.goal_pos, env.bombs, env.visited_map)
        frames=[]
        stepCount=0
        frame=env.render()
        frames.append(frame)
        for t in range(max_timesteps):
            action = ppo.policy_old.act(state, memory)
            state, reward, done, truncated, _ = env.step(action)
            state = encode_state(env.player_pos, env.goal_pos, env.bombs, env.visited_map)
            ep_reward += reward
            stepCount+=1
            frame=env.render()
            frames.append(frame)
            if done:
                break

        print('Episode: {}\tReward: {}\tStep: {}'.format(ep, int(ep_reward),stepCount))
        gif_filename = f"{directory}ppo_cnn_bomb_ep{ep}.gif"
        frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
        imageio.mimsave(gif_filename, frames_cleaned, fps=3)
        print(f"✅ GIF saved: {gif_filename}")
        ep_reward = 0
        env.close()

if __name__ == "__main__":
    main()

# from CNNtrain import test
# test()