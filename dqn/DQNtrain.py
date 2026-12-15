import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bombOrigin import BombEscapeEnv
from DQN import DQN
import torch
import torch.nn as nn
import numpy as np
if not hasattr(np, 'bool8'):
    np.bool8 = np.bool_
import imageio



from plotGraph import plotGraph
from log import create_dir
DIR = './dqn/logs/'
DIR = create_dir(DIR)

device = torch.device("cpu")

def main():
    env_name="bombEscape"
    env = BombEscapeEnv(grid_size=100,num_bombs=100,bomb_move=0.5)
    net = DQN(env)

    Load_Net = 0
    if Load_Net==1:
        load_net_path = './epsiode_2575_reward_10.0.pkl'
        print("Load old net and the path is:",load_net_path)
        net.e_net = torch.load(load_net_path)
        net.t_net = torch.load(load_net_path)
        
    max_score = 0

    # logging variables
    log_interval = 50
    running_reward = 0
    avg_length = 0
    timestep = 0


    reward_log = []
    success_log = []
    success_count=0
    grid_size = env.grid_size
    heatmap = np.zeros((grid_size, grid_size))
    episode_num=0
    plot = True

    for i in range(10000):
        state, info = env.reset() # Modified line: unpack the tuple
        epoch_reward = 0
        for step in range(350):
            action = net.decide(state,step=step)
            next_state, reward, done, truncated, info = env.step(action) # Also unpack the tuple here
            epoch_reward += reward
            net.replayer.store(state, action, reward, next_state, done)
            net.learn_step += 1
            #记录到heatmap
            x, y = env.player_pos
            heatmap[x, y] += 1
            if net.learn_step >= net.replayer_start_size // 2 and net.learn_step % 4 == 0:
                if net.start_learn == False:
                    net.start_learn = True
                    print('Start Learn!')

                loss = net.learn()
            
            state = next_state

            if done:
                save_net_path = DIR
                running_reward+=epoch_reward
                avg_length += step
                episode_num += 1
                if env.player_pos == env.goal_pos:
                    success_count += 1
                if epoch_reward > max_score:
                    name = "maxRewardEpisode.pkl"
                    torch.save(net.e_net, save_net_path+name)
                    max_score = epoch_reward
                #logging
                if i%log_interval==0:
                    avg_length = int(avg_length/log_interval)
                    running_reward = int((running_reward/log_interval))
                    running_success = int((success_count*100/episode_num))
                    print(f"✅成功率: {running_success}%")
                    reward_log.append(running_reward)
                    success_log.append(running_success)
                    success_count=0
                    episode_num=0
                    print('Episode {} \t avg length: {} \t reward: {}'.format(i, avg_length, running_reward))
                    running_reward=0
                break
    name ="dqn.pkl"
    torch.save(net.e_net, save_net_path + name)
    if plot:
        plotGraph(reward_log, success_log, heatmap, log_interval,DIR,'dqn')


def test():
    env_name="bombEscape"
    env = BombEscapeEnv()
    net = DQN(env)

    Load_Net = 1
    n_episodes = 3
    max_timesteps = 50

    if Load_Net==1:
        load_net_path = f'{DIR}maxRewardEpisode.pkl'
        print("Load old net and the path is:",load_net_path)
        net.e_net = torch.load(load_net_path,weights_only=False)
        net.t_net = torch.load(load_net_path,weights_only=False)
    max_score = 0
    # mse = nn.MSELoss()
    # opt = torch.optim.RMSprop(net.e_net.parameters(), lr=0.0015)
 

    for ep in range(1, n_episodes+1):
        ep_reward = 0
        state,_ = env.reset()
        frames=[]
        stepCount=0
        frame=env.render()
        frames.append(frame)
        for t in range(max_timesteps):
            action = net.decide(state,step=t)
            state, reward, done, truncated, _ = env.step(action)
            ep_reward += reward
            stepCount+=1
            frame=env.render()
            frames.append(frame)
            if done:
                break

        print('Episode: {}\tReward: {}\tStep: {}'.format(ep, int(ep_reward),stepCount))
        gif_filename = f"{DIR}dqn_bomb_ep{ep}.gif"
        frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
        imageio.mimsave(gif_filename, frames_cleaned, fps=3)
        print(f"✅ GIF saved: {gif_filename}")
        ep_reward = 0
        env.close()

