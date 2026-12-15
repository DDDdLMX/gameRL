# 成功率一直为0, 可能是memory里的数据都没走到终点, 质量太差

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gym
import time

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bomb import BombEscapeEnv
from DDPG import DDPG

if not hasattr(np, 'bool8'):
    np.bool8 = np.bool_
import imageio

from plotGraph import plotGraph
from log import create_dir
DIR = './ddpg/logs/'
# DIR = create_dir(DIR)

#####################  hyper parameters  ####################
EPISODES = 10000
EP_STEPS = 350            #1400
LR_ACTOR = 0.001
LR_CRITIC = 0.002
GAMMA = 0.95
TAU = 0.01
# MEMORY_CAPACITY = 10000
MEMORY_CAPACITY = 10000
BATCH_SIZE = 32
RENDER = False
ENV_NAME="DDPGBombEscape"


############################### Training ######################################
# Define the env in gym
env = BombEscapeEnv(grid_size=7, num_bombs=5,bomb_move=0.5)
s_dim = len(env.observation_space.nvec)
a_dim = env.action_space.n
a_bound = env.action_space.n
a_low_bound = 0

ddpg = DDPG(a_dim, s_dim, a_bound)
var = 3 #variance, the controller of exploration which will decay during training process
t1 = time.time()
log_interval = 50



def main():
    global var, env

    # logging variables
    plot = True
    running_reward = 0
    avg_length = 0

    reward_log = []
    success_log = []
    successCount=0
    grid_size = env.grid_size
    heatmap = np.zeros((grid_size, grid_size))

    for i in range(EPISODES):
        # if i == 5000:
        #     env.close()
        #     env = BombEscapeEnv()
        s, _ = env.reset()
        ep_r = 0
        if (i%log_interval==0):
            print('✅ 成功率: ', successCount*2)  #log_interval == 50
            avg_length = int(avg_length/log_interval)
            running_reward = int((running_reward/log_interval))
            print('Episode {} \t avg length: {} \t reward: {}'.format(i, avg_length, running_reward))
            reward_log.append(running_reward)
            success_log.append(successCount*2)
            running_reward = 0
            avg_length = 0
            successCount = 0
        for j in range(EP_STEPS):
            if RENDER: 
                env.render()
            # add explorative noise to action
            a = ddpg.choose_action(s)
            # 对于离散动作，添加探索噪声
            if np.random.random() < var * 0.1:  # 探索概率
                a = np.random.randint(0, a_bound)
            s_, r, done, truncated, info = env.step(a)
            ddpg.store_transition(s, a, r/10, s_) # store the transition to memory

            if ddpg.pointer > MEMORY_CAPACITY/10 and i%3 ==0:
                var *= 0.9995 # decay the exploration controller factor
                ddpg.learn()
        
            s = s_
            ep_r += r


            #记录到heatmap
            x, y = env.player_pos
            heatmap[x, y] += 1
            running_reward += r

            if i % 2000 == 0:
                torch.save(ddpg.actor_eval.state_dict(), '{}DDPG_{}.pth'.format(DIR,ENV_NAME))
            if done:
                if env.player_pos == env.goal_pos:
                    successCount += 1
                #print('Episode: ', i, ' Reward: %i' % (ep_r), 'Explore: %.2f' % var, 'Steps: %i' % j)
                break
        avg_length += j
    print('Running time: ', time.time() - t1)

    if plot:
        plotGraph(reward_log, success_log, heatmap, log_interval,DIR,'ddpg')

def test(env = BombEscapeEnv()):
    n_episodes = 3
    max_timesteps = 300
    filename = "DDPG_{}.pth".format(ENV_NAME)
    directory = DIR
    ddpg  = DDPG(a_dim, s_dim, a_bound)

    ddpg.actor_eval.load_state_dict(torch.load(directory+filename))

    for ep in range(1, n_episodes+1):
        ep_reward = 0
        state,_ = env.reset()
        frames=[]
        stepCount=0
        frame=env.render()
        frames.append(frame)
        for t in range(max_timesteps):
            action = ddpg.choose_action(state)
            state, reward, done, truncated, _ = env.step(action)
            ep_reward += reward
            stepCount+=1
            frame=env.render()
            frames.append(frame)
            if done:
                break

        print('Episode: {}\tReward: {}\tStep: {}'.format(ep, int(ep_reward),stepCount))
        gif_filename = f"{directory}ddpg_bomb_ep{ep}.gif"
        frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
        imageio.mimsave(gif_filename, frames_cleaned, fps=3)
        print(f"✅ GIF saved: {gif_filename}")
        ep_reward = 0
        env.close()

def find_bomb(arr,x,y, cut_size):
    end = len(arr)
    result = []
    for even in range(2,end,2):
        arr[even] -= x
        arr[even+1] -= y
        if arr[even] in range(cut_size) and arr[even+1] in range(cut_size):  # 偶数 index
            result.append(arr[even])
            result.append(arr[even+1])

    return result

def cut(directory='./ddpg/logs/3/',cut_size = 3):
    print("start cut")
    train = True
    timestep = 0
    save_gif = True

    n_episodes = 10000
    max_timesteps = 300
    filename1 = "DDPG_base1.pth"
    filename2 = "DDPG_base2.pth"

    ddpg1  = DDPG(a_dim, 4, a_bound)
    ddpg1.actor_eval.load_state_dict(torch.load(directory+filename1))
    ddpg2  = DDPG(a_dim, 6, a_bound)
    ddpg2.actor_eval.load_state_dict(torch.load(directory+filename2))
    

    if train:
        ddpg_train = DDPG(a_dim, s_dim, a_bound)


    #logging variables
    log_interval = 50
    running_reward = 0
    avg_length = 0
    ep_num = 0

    reward_log = []
    success_log = []
    success_count=0
    grid_size = env.grid_size
    heatmap = np.zeros((grid_size, grid_size))


    def cutTest():
        nonlocal timestep, ep_num
        state,_ = env.reset()
        ep_reward = 0
        stepCount=0
        frames=[]
        if save_gif and ep%1000==0:
            frame=env.render()
            frames.append(frame)
        for step in range(max_timesteps):
            x=env.player_pos[0]
            y=env.player_pos[1]
            state_cut=state[:]
            bombs = find_bomb(state_cut,x,y-1, cut_size)
            if len(bombs) == 0:
                if x == grid_size-1:
                    action = 3
                elif y == grid_size-1:
                    action = 1
                else:
                    action = 1
                    # action = np.random.choice([1, 3])
            elif len(bombs) == 2:
                state_cut = [0,0,bombs[0],bombs[1]]
                state_cut = np.array(state_cut)
                action = ddpg1.choose_action(state_cut)                 
            else:
                state_cut = [0,0,bombs[0],bombs[1],bombs[2],bombs[3]]
                state_cut = np.array(state_cut)
                action = ddpg2.choose_action(state_cut) 
            state_, reward, done, truncated, _ = env.step(action)
            ep_reward += reward
            stepCount+=1
            timestep+=1
            heatmap[x, y] += 1
            if save_gif and ep%1000==0:
                frame=env.render()
                frames.append(frame)
            
            if train:  
                ddpg_train.store_transition(state, action, reward/10,state_)
                if ddpg_train.pointer > MEMORY_CAPACITY and ep%3 ==0:
                # if ddpg_train.pointer > MEMORY_CAPACITY:
                    ddpg_train.cutlearn()
            state = state_
            if done:
                goal = 1 if env.player_pos == env.goal_pos else 0
                ep_num += 1
                return frames,ep_reward,stepCount, goal
        return frames,ep_reward,stepCount, 0

    for ep in range(1, n_episodes+1): 
        frames,ep_reward,stepCount, goal =cutTest()
        if goal:
            success_count += 1
        
        #logging
        running_reward += ep_reward
        avg_length += stepCount
        if ep % log_interval == 0:
            avg_length = int(avg_length/log_interval)
            running_reward = int((running_reward/log_interval))
            running_success = int((success_count*100/ep_num))
            print(f"✅成功率: {running_success}%")
            reward_log.append(running_reward)
            success_log.append(running_success)
            success_count=0
            print('Episode {} \t avg length: {} \t reward: {}'.format(ep, avg_length, running_reward))
            running_reward = 0
            avg_length = 0
            ep_num = 0
        if train and ep % 1000 == 0:
            torch.save(ddpg_train.actor_eval.state_dict(), '{}DDPG_train.pth'.format(directory))
        if save_gif and ep%1000==0:
            print('Episode: {}\tReward: {}\tStep: {}'.format(ep, int(ep_reward),stepCount))
            gif_filename = f"{directory}ddpg_bomb_ep{ep}.gif"
            frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
            imageio.mimsave(gif_filename, frames_cleaned, fps=3)
            print(f"✅ GIF saved: {gif_filename}")
    plotGraph(reward_log, success_log, heatmap, log_interval,directory,'ddpg_cut',show=True)
    print("done")

def thousandTest(directory='./ddpg/logs/3/'):
    print("start thousandTest")


    n_episodes = 10000
    max_timesteps = 300
    filename = "DDPG_train.pth"
    save_gif = False

    ddpg  = DDPG(a_dim, s_dim, a_bound)
    ddpg.actor_eval.load_state_dict(torch.load(directory+filename))


    #logging variables
    log_interval = 50
    running_reward = 0
    avg_length = 0
    ep_num = 0

    reward_log = []
    success_log = []
    success_count=0
    grid_size = env.grid_size
    heatmap = np.zeros((grid_size, grid_size))


    def episodeTest():
        nonlocal ep_num
        state,_ = env.reset()
        ep_reward = 0
        stepCount=0
        frames=[]
        if save_gif and ep%1000 ==0:
            frame=env.render()
            frames.append(frame)
        for step in range(max_timesteps):
            x=env.player_pos[0]
            y=env.player_pos[1]
            action = ddpg.choose_action(state)
            state, reward, done, truncated, _ = env.step(action)
            ep_reward += reward
            stepCount+=1
            heatmap[x, y] += 1
            if save_gif and ep%1000 ==0:
                frame=env.render()
                frames.append(frame)
            
            if done:
                goal = 1 if env.player_pos == env.goal_pos else 0
                ep_num += 1
                return frames,ep_reward,stepCount,goal
        return frames, ep_reward,stepCount,0

    for ep in range(1, n_episodes+1): 
        frames,ep_reward,stepCount, goal =episodeTest()
        if goal:
            success_count += 1
        
        #logging
        running_reward += ep_reward
        avg_length += stepCount
        if ep % log_interval == 0:
            avg_length = int(avg_length/log_interval)
            running_reward = int((running_reward/log_interval))
            running_success = int((success_count*100/ep_num))
            print(f"✅成功率: {running_success}%")
            reward_log.append(running_reward)
            success_log.append(running_success)
            success_count=0
            print('Episode {} \t avg length: {} \t reward: {}'.format(ep, avg_length, running_reward))
            running_reward = 0
            avg_length = 0
            ep_num = 0
        if save_gif and ep%1000 ==0:
            print('Episode: {}\tReward: {}\tStep: {}'.format(ep, int(ep_reward),stepCount))
            gif_filename = f"{directory}ppo_bomb_ep{ep}.gif"
            frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
            imageio.mimsave(gif_filename, frames_cleaned, fps=3)
            print(f"✅ GIF saved: {gif_filename}")
    plotGraph(reward_log, success_log, heatmap, log_interval,directory,'ppo_thousandTest',show=True)
    env.close()
    print("done")
 

cut()
thousandTest()