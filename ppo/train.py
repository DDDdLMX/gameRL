import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bomb import BombEscapeEnv
# from bombOrigin import BombEscapeEnv
from memory import Memory
from ppo import PPO
from rnd import RNDModel #RND
import torch
import numpy as np
from torch.distributions import Categorical
if not hasattr(np, 'bool8'):
    np.bool8 = np.bool_
import imageio

from plotGraph import plotGraph
from log import create_dir
DIR = './ppo/logs/'
device = 'cpu'

############## Hyperparameters ##############
env_name="bombEscape"
# creating environment
plot=True
default = False
save_gif = False
solved_reward = 2000         # stop training if avg_reward > solved_reward
log_interval = 50           # print avg reward in the interval
max_episodes = 30000         # max training episodes
max_timesteps = 1000         # max timesteps in one episode
n_latent_var = 128           # number of variables in hidden layer #先前是64
update_timestep = 100     # update policy every n timesteps #先前是100
lr = 0.0001                #降低学习率，先前是0.0002
betas = (0.9, 0.999)
gamma = 0.99                # discount factor
K_epochs = 10                #减少训练轮数，先前是6
eps_clip = 0.2             #增加clip参数，先前是0.1    
random_seed = 123
padding_size=3
#############################################


def main():
    if not default:
        train_episode = int(input("输入要训练多少局: "))
        grid_size = int(input("输入网格大小: "))
        num_bombs = int(input("输入炸弹数量: "))
        bomb_move = float(input("输入炸弹移动概率: "))
        # chase_range = int(input("输入炸弹追击范围: "))
        # env = BombEscapeEnv(grid_size=grid_size,num_bombs=num_bombs,bomb_move=bomb_move,chase_range=chase_range)
        env = BombEscapeEnv(grid_size=grid_size,num_bombs=num_bombs,bomb_move=bomb_move)

    else:
        # env = BombEscapeEnv(bomb_move=0.2)
        env = BombEscapeEnv()
        train_episode = max_episodes
    global DIR
    DIR = create_dir(DIR)
    state_dim = len(env.observation_space.nvec)  # 等于 12
    action_dim = env.action_space.n
   

    if random_seed:
        torch.manual_seed(random_seed)
        env.reset()


    memory = Memory()
    padding_size=1
    ppo = PPO(state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None)
    rnd = RNDModel(state_dim).to(device) #RND
    intrinsic_reward_coef = 0.05 #RND
    print(lr,betas)

    # logging variables
    running_reward = 0
    avg_length = 0
    timestep = 0


    reward_log = []
    success_log = []
    success_count=0
    grid_size = env.grid_size
    heatmap = np.zeros((grid_size, grid_size))
    episode_num=0



    # training loop
    for i_episode in range(1, train_episode+1):
        # if i_episode == 5000:
        #     env.close()
        #     env = BombEscapeEnv(bomb_move=0.5)
        state, _ = env.reset()
        for t in range(max_timesteps):
            timestep += 1

            # Running policy_old:
            action = ppo.policy_old.act(state, memory)
            state, reward, done, truncated, _ = env.step(action)

            #记录到heatmap
            x, y = env.player_pos
            heatmap[x, y] += 1

            # RND intrinsic reward 计算
            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
            intrinsic_reward = rnd(state_tensor).item()
            reward = reward + intrinsic_reward_coef * intrinsic_reward

            
            # Saving reward and is_terminal:
            memory.rewards.append(reward)
            memory.is_terminals.append(done)
            # update if its time
            if timestep % update_timestep == 0:
                ppo.update(memory)  #每update_timestep收集的数据会训练k_epoch次
                rnd.update(torch.stack(memory.states).to(device).float())  #RND
                memory.clear_memory()
                timestep = 0

            running_reward += reward
            if done:
                episode_num += 1
                if env.player_pos == env.goal_pos:
                    success_count += 1
                break

        avg_length += t


        # logging
        if i_episode % log_interval == 0:
            avg_length = int(avg_length/log_interval)
            running_reward = int((running_reward/log_interval))
            running_success = int((success_count*100/(episode_num+1)))
            print(f"✅成功率: {running_success}%")
            reward_log.append(running_reward)
            success_log.append(running_success)
            success_count=0
            episode_num=0
            print('Episode {} \t avg length: {} \t reward: {}'.format(i_episode, avg_length, running_reward))
            running_reward = 0
            avg_length = 0
        if i_episode % 2000 == 0:
            torch.save(ppo.policy.state_dict(), '{}PPO.pth'.format(DIR))

    if plot:
      plotGraph(reward_log, success_log, heatmap, log_interval,DIR,'ppo')
    
    # test(env, directory= DIR)


def test(env=BombEscapeEnv(), directory=''):
    state_dim = len(env.observation_space.nvec)
    action_dim = env.action_space.n


    n_episodes = 3
    max_timesteps = 300


    filename = "PPO.pth"

    memory = Memory()
    ppo = PPO(state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None)
    
    ppo.policy_old.load_state_dict(torch.load(directory+filename))

    for ep in range(1, n_episodes+1):
        ep_reward = 0
        state,_ = env.reset()
        frames=[]
        stepCount=0
        frame=env.render()
        frames.append(frame)
        for t in range(max_timesteps):
            action = ppo.policy_old.act(state, memory)
            state, reward, done, truncated, _ = env.step(action)
            ep_reward += reward
            stepCount+=1
            frame=env.render()
            frames.append(frame)
            if done:
                break

        print('Episode: {}\tReward: {}\tStep: {}'.format(ep, int(ep_reward),stepCount))
        gif_filename = f"{directory}ppo_bomb_ep{ep}.gif"
        frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
        imageio.mimsave(gif_filename, frames_cleaned, fps=3)
        print(f"✅ GIF saved: {gif_filename}")
        ep_reward = 0
        env.close()





def netMigrate(new_state_dim,action_dim):
    filename = "PPO.pth"
    directory = DIR


    # 加载旧模型参数
    old_state_dict = torch.load(directory + filename)

    ppo = PPO(new_state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None)


    # 当前大模型的参数
    new_state_dict = ppo.policy_old.state_dict()

    # 手动复制旧参数到新模型中（只有 shape 匹配的才复制）
    for name, param in old_state_dict.items():
        if name in new_state_dict:
            if param.shape == new_state_dict[name].shape:
                new_state_dict[name] = param
                print(f"loading layer '{name}'")
            else:
                print(f"Skipping layer '{name}': shape mismatch {param.shape} vs {new_state_dict[name].shape}")
        else:
            print(f"Skipping unknown layer '{name}'")

    # 加载更新后的 state_dict
    ppo.policy.load_state_dict(new_state_dict)
    ppo.policy_old.load_state_dict(new_state_dict)

    return ppo

def course(course_name,step, train_episode, grid_size, num_bombs, bomb_move, pretrain):
    print("start course")
    global DIR
    if step == 0 and not pretrain: #第一步重头, 后面每一步都连着
    # if not pretrain: #每一步都重头
        env = BombEscapeEnv(grid_size=grid_size,num_bombs=num_bombs,bomb_move=bomb_move)
        state_dim = len(env.observation_space.nvec)  
        action_dim = env.action_space.n
        ppo = PPO(state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None)
    else: #pretrain+后面每一步都连着
        if step == 0:
            DIR = './ppo/logs/pretrain/'  # pretrain/ 可以改成任意的
        else:
            DIR = './ppo/logs/{}/step{}/'.format(course_name,step)
        env = BombEscapeEnv(grid_size=grid_size,num_bombs=num_bombs,bomb_move=bomb_move)
        state_dim = len(env.observation_space.nvec)  
        action_dim = env.action_space.n
        ppo = netMigrate(state_dim,action_dim)

   
    if random_seed:
        torch.manual_seed(random_seed)
        env.reset()


    memory = Memory()
    rnd = RNDModel(state_dim).to(device) #RND
    intrinsic_reward_coef = 0.05 #RND
    print(lr,betas)

    # logging variables
    running_reward = 0
    avg_length = 0
    timestep = 0

    reward_log = []
    success_log = []
    success_count=0
    grid_size = env.grid_size
    heatmap = np.zeros((grid_size, grid_size))
    episode_num=0


    # training loop
    for i_episode in range(1, train_episode+1):
        # if i_episode == 5000:
        #     env.close()
        #     env = BombEscapeEnv(grid_size=3,num_bombs=3,bomb_move=0.1)
        #     new_state_dim = len(env.observation_space.nvec)  # 等于 12
        #     ppo = netMigrate(new_state_dim,action_dim)
        #     rnd = RNDModel(new_state_dim).to(device)
        #     grid_size = env.grid_size
        #     reward_log = []
        #     success_log = []
        #     heatmap = np.zeros((grid_size, grid_size))
        #     memory.clear_memory()
        
        state, _ = env.reset()
        for t in range(max_timesteps):
            timestep += 1

            # Running policy_old:
            action = ppo.policy_old.act(state, memory)
            state, reward, done, truncated, _ = env.step(action)

            #记录到heatmap
            x, y = env.player_pos
            heatmap[x, y] += 1

            # RND intrinsic reward 计算
            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
            intrinsic_reward = rnd(state_tensor).item()
            reward = reward + intrinsic_reward_coef * intrinsic_reward
            
            # Saving reward and is_terminal:
            memory.rewards.append(reward)
            memory.is_terminals.append(done)
            # update if its time
            if timestep % update_timestep == 0:
                ppo.update(memory)  #每update_timestep收集的数据会训练k_epoch次
                rnd.update(torch.stack(memory.states).to(device).float())  #RND
                memory.clear_memory()
                # timestep = 0

            running_reward += reward
            if done:
                episode_num += 1
                if env.player_pos == env.goal_pos:
                    success_count += 1
                break

        avg_length += t


        # logging
        if i_episode % log_interval == 0:
            avg_length = int(avg_length/log_interval)
            running_reward = int((running_reward/log_interval))
            running_success = int((success_count*2))
            print(f"✅成功率: {running_success}%")
            reward_log.append(running_reward)
            success_log.append(running_success)
            success_count=0
            episode_num=0
            print('Episode {} \t avg length: {} \t reward: {}'.format(i_episode, avg_length, running_reward))
            running_reward = 0
            avg_length = 0
    
    DIR = './ppo/logs/{}/step{}/'.format(course_name,step+1)
    os.makedirs(DIR, exist_ok=True)
    torch.save(ppo.policy.state_dict(), '{}PPO.pth'.format(DIR))

    if plot:
        plotGraph(reward_log, success_log, heatmap, log_interval,DIR,'ppo',show=False)

    test(env, directory= DIR)
    return success_log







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

def cut(env=BombEscapeEnv(grid_size=7, num_bombs=5,bomb_move=0.5), directory='./ppo/logs/3/',cut_size = 3):
    print("start cut")
    train = False
    timestep = 0
    update_timestep = 100
    state_dim = len(env.observation_space.nvec)
    action_dim = env.action_space.n

    max_timesteps = 300
    filename1 = "PPO_base1.pth"
    filename2 = "PPO_base2.pth"

    memory1 = Memory()
    memory2 = Memory()
    memory_train = Memory()
    ppo1 = PPO(4, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None) #4是player+1个bomb
    ppo1.policy_old.load_state_dict(torch.load(directory+filename1))
    ppo2 = PPO(6, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None) #4是player+2个bomb
    ppo2.policy_old.load_state_dict(torch.load(directory+filename2))

    if train:
        actions_train = []
        ppo_train = PPO(state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None)
        # ppo_train.policy_old.load_state_dict(torch.load('./ppo/logs/test/PPO.pth'))
        # rnd = RNDModel(state_dim).to(device) #RND
        # intrinsic_reward_coef = 0.05 #RND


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
            if train:
                state_train = torch.from_numpy(state).float().to(device)
                action_probs = ppo_train.policy_old.action_layer(state_train)
                dist = Categorical(action_probs)
                action_train = dist.sample()
                actions_train.append(action_train)
                memory_train.states.append(state_train)
            state_cut=state[:]
            bombs = find_bomb(state_cut,x,y, cut_size)
            if len(bombs) == 0:
                if x == grid_size-1:
                    action = 3
                    action_probs = torch.tensor([0,0,0,1,0])
                elif y == grid_size-1:
                    action = 1
                    action_probs = torch.tensor([0,1,0,0,0])
                else:
                    action = 1
                    action_probs = torch.tensor([0,1,0,0,0])
                    # action = np.random.choice([1, 3])
            elif len(bombs) == 2:
                state_cut = [0,0,bombs[0],bombs[1]]
                state_cut = np.array(state_cut)
                action,action_probs = ppo1.policy_old.actCut(state_cut, memory1) 
            else:
                state_cut = [0,0,bombs[0],bombs[1],bombs[2],bombs[3]]
                state_cut = np.array(state_cut)
                action,action_probs = ppo2.policy_old.actCut(state_cut, memory2) 
                
            state, reward, done, truncated, _ = env.step(action)
            ep_reward += reward
            stepCount+=1
            timestep+=1
            heatmap[x, y] += 1
            if save_gif and ep%1000==0:
                frame=env.render()
                frames.append(frame)
            
            if train:  
                # # RND intrinsic reward 计算
                # state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
                # intrinsic_reward = rnd(state_tensor).item()
                # reward = reward + intrinsic_reward_coef * intrinsic_reward
                
                memory_train.rewards.append(reward)
                memory_train.is_terminals.append(done)
                action=torch.tensor(action)
                memory_train.actions.append(action)
                dist = Categorical(action_probs)         
                memory_train.logprobs.append(dist.log_prob(action))
            
                if timestep % update_timestep == 0:
                    ppo_train.updateCut(memory_train, actions_train)  #每update_timestep收集的数据会训练k_epoch次
                    # rnd.update(torch.stack(memory_train.states).to(device).float())  #RND
                    memory_train.clear_memory()
                    actions_train.clear()
                    timestep = 0

            if done:
                goal = 1 if env.player_pos == env.goal_pos else 0
                ep_num += 1
                return frames,ep_reward,stepCount, goal
        return frames,ep_reward,stepCount, 0

    for ep in range(1, max_episodes +1): 
        frames,ep_reward,stepCount, goal =cutTest()
        memory1.clear_memory()
        memory2.clear_memory()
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
            torch.save(ppo_train.policy.state_dict(), '{}PPO_train.pth'.format(directory))
        if save_gif and ep%1000==0:
            print('Episode: {}\tReward: {}\tStep: {}'.format(ep, int(ep_reward),stepCount))
            gif_filename = f"{directory}ppo_bomb_ep{ep}.gif"
            frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
            imageio.mimsave(gif_filename, frames_cleaned, fps=3)
            print(f"✅ GIF saved: {gif_filename}")
    plotGraph(reward_log, success_log, heatmap, log_interval,directory,'ppo_cut',show=True)
    print("done")

def thousandTest(env=BombEscapeEnv(grid_size=7, num_bombs=5,bomb_move=0.5), directory='./ppo/logs/3/'):
    print("start thousandTest")
    state_dim = len(env.observation_space.nvec)
    action_dim = env.action_space.n

    max_timesteps = 300
    filename = "PPO_train.pth"

    memory = Memory()
    ppo = PPO(state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None)
    ppo.policy_old.load_state_dict(torch.load(directory+filename))


    #logging variables
    log_interval = 50
    running_reward = 0
    avg_length = 0

    reward_log = []
    success_log = []
    success_count=0
    grid_size = env.grid_size
    heatmap = np.zeros((grid_size, grid_size))


    def episodeTest():
        state,_ = env.reset()
        ep_reward = 0
        stepCount=0
        frames=[]
        if save_gif and ep%1000 == 0:
            frame=env.render()
            frames.append(frame)
        for step in range(max_timesteps):
            x=env.player_pos[0]
            y=env.player_pos[1]
            action = ppo.policy_old.act(state, memory)
            state, reward, done, truncated, _ = env.step(action)
            ep_reward += reward
            stepCount+=1
            heatmap[x, y] += 1
            if save_gif and ep%1000 == 0: 
                frame=env.render()
                frames.append(frame)
            
            if done:
                goal = 1 if env.player_pos == env.goal_pos else 0
                memory.clear_memory()
                return frames,ep_reward,stepCount,goal
        memory.clear_memory()
        return frames, ep_reward,stepCount,0

    for ep in range(1, 10000+1): 
        frames,ep_reward,stepCount, goal =episodeTest()
        if goal:
            success_count += 1
        
        #logging
        running_reward += ep_reward
        avg_length += stepCount
        if ep % log_interval == 0:
            avg_length = int(avg_length/log_interval)
            running_reward = int((running_reward/log_interval))
            running_success = int((success_count*2))
            print(f"✅成功率: {running_success}%")
            reward_log.append(running_reward)
            success_log.append(running_success)
            success_count=0
            print('Episode {} \t avg length: {} \t reward: {}'.format(ep, avg_length, running_reward))
            running_reward = 0
            avg_length = 0
        if save_gif and ep%1000 == 0:
            print('Episode: {}\tReward: {}\tStep: {}'.format(ep, int(ep_reward),stepCount))
            gif_filename = f"{directory}ppo_bomb_ep{ep}.gif"
            frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
            imageio.mimsave(gif_filename, frames_cleaned, fps=3)
            print(f"✅ GIF saved: {gif_filename}")
    plotGraph(reward_log, success_log, heatmap, log_interval,directory,'ppo_thousandTest',show=True)
    env.close()
    print("done")


#由要训练的网络决定action， 但学两个3x3网络的action
def cutBehaviorCloning(env=BombEscapeEnv(grid_size=7, num_bombs=5,bomb_move=0.5), directory='./ppo/logs/3/',cut_size = 3):
    print("start cut")
    train = True
    timestep = 0
    update_timestep = 100
    state_dim = len(env.observation_space.nvec)
    action_dim = env.action_space.n

    n_episodes = 10000
    max_timesteps = 300
    filename1 = "PPO_base1.pth"
    filename2 = "PPO_base2.pth"

    memory1 = Memory()
    memory2 = Memory()
    memory_train = Memory()
    ppo1 = PPO(4, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None) #4是player+1个bomb
    ppo1.policy_old.load_state_dict(torch.load(directory+filename1))
    ppo2 = PPO(6, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None) #4是player+2个bomb
    ppo2.policy_old.load_state_dict(torch.load(directory+filename2))

    
    ppo_train = PPO(state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None)
    expert_actions=[]
    # ppo_train.policy_old.load_state_dict(torch.load('.ppo/logs/test/PPO.pth'))
    # rnd = RNDModel(state_dim).to(device) #RND
    # intrinsic_reward_coef = 0.05 #RND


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
        nonlocal timestep, ep_num, expert_actions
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
            action = ppo_train.policy_old.act(state,memory_train)
            state_cut=state[:]
            bombs = find_bomb(state_cut,x,y,cut_size)
            if len(bombs) == 0:
                if x == grid_size-1:
                    expert_action = 3
                elif y == grid_size-1:
                    expert_action = 1
                else:
                    expert_action = 1
                    # expert_action = np.random.choice([1, 3])
            elif len(bombs) == 2:
                state_cut = [0,0,bombs[0],bombs[1]]
                state_cut = np.array(state_cut)
                expert_action = ppo1.policy_old.act(state_cut, memory1) 
            else:
                state_cut = [0,0,bombs[0],bombs[1],bombs[2],bombs[3]]
                state_cut = np.array(state_cut)
                expert_action = ppo2.policy_old.act(state_cut, memory2) 
            expert_actions.append(expert_action)
            state, reward, done, truncated, _ = env.step(action)
            ep_reward += reward
            stepCount+=1
            timestep+=1
            heatmap[x, y] += 1
            if save_gif and ep%1000==0:
                frame=env.render()
                frames.append(frame)
            
            
            # # RND intrinsic reward 计算
            # state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
            # intrinsic_reward = rnd(state_tensor).item()
            # reward = reward + intrinsic_reward_coef * intrinsic_reward
               
            memory_train.rewards.append(reward)
            memory_train.is_terminals.append(done)
          
            if timestep % update_timestep == 0:
                ppo_train.updateBehaviorCloning(memory_train,expert_actions)  #每update_timestep收集的数据会训练k_epoch次
                # rnd.update(torch.stack(memory_train.states).to(device).float())  #RND
                memory_train.clear_memory()
                timestep = 0
                expert_actions.clear()

            if done:
                goal = 1 if env.player_pos == env.goal_pos else 0
                ep_num += 1
                return frames,ep_reward,stepCount, goal
        return frames,ep_reward,stepCount, 0

    for ep in range(1, n_episodes+1): 
        frames,ep_reward,stepCount, goal =cutTest()
        memory1.clear_memory()
        memory2.clear_memory()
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
            torch.save(ppo_train.policy.state_dict(), '{}PPO_train.pth'.format(directory))
        if save_gif and ep%1000==0:
            print('Episode: {}\tReward: {}\tStep: {}'.format(ep, int(ep_reward),stepCount))
            gif_filename = f"{directory}ppo_bomb_ep{ep}.gif"
            frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
            imageio.mimsave(gif_filename, frames_cleaned, fps=3)
            print(f"✅ GIF saved: {gif_filename}")
    plotGraph(reward_log, success_log, heatmap, log_interval,directory,'ppo_cut',show=True)
    print("done")
 

#训练好3个网络再切割, 335577, 同时也训练这3个网络
def cutStep(env=BombEscapeEnv(grid_size=7, num_bombs=5,bomb_move=0.5), directory='./ppo/logs/训练好3个网络再切割, 335577/'):
    print("start cut")
    timestep = 0
    state_dim = len(env.observation_space.nvec)
    action_dim = env.action_space.n

    n_episodes = 10000
    max_timesteps = 300
    filename1 = "PPO_1.pth"
    filename2 = "PPO_2.pth"
    filename3 = "PPO_3.pth"

    memory1 = Memory()
    memory2 = Memory()
    memory3 = Memory()
    ppo1 = PPO(state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None) #4是player+1个bomb
    ppo1.policy_old.load_state_dict(torch.load(directory+filename1))
    ppo2 = PPO(state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None) #4是player+2个bomb
    ppo2.policy_old.load_state_dict(torch.load(directory+filename2))
    ppo3 = PPO(state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None) #4是player+2个bomb
    ppo3.policy_old.load_state_dict(torch.load(directory+filename3))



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
        map=np.zeros((grid_size, grid_size), dtype=bool)
        if save_gif and ep%1000==0:
            frame=env.render()
            frames.append(frame)
        for step in range(max_timesteps):
            x=env.player_pos[0]
            y=env.player_pos[1]
            map[x,y]=True
            if map[2,2]==True and map[4,4]==True:
                action = ppo3.policy_old.act(state, memory3) 
                state, reward, done, truncated, _ = env.step(action)
                memory3.rewards.append(reward)
                memory3.is_terminals.append(done)
            elif map[2,2]==True and map[4,4]==False:
                action = ppo2.policy_old.act(state, memory2) 
                state, reward, done, truncated, _ = env.step(action)
                memory2.rewards.append(reward)
                memory2.is_terminals.append(done)
            else:
                action = ppo1.policy_old.act(state, memory1) 
                state, reward, done, truncated, _ = env.step(action)
                memory1.rewards.append(reward)
                memory1.is_terminals.append(done)
                
            ep_reward += reward
            stepCount+=1
            timestep+=1
            heatmap[x, y] += 1
            if save_gif and ep%1000==0:
                frame=env.render()
                frames.append(frame)

            if timestep % (update_timestep*10) == 0:
                if len(memory1.states) > 100: 
                    ppo1.update(memory1)
                    memory1.clear_memory()
                if len(memory2.states) > 100: 
                    ppo2.update(memory2)
                    memory2.clear_memory()
                if len(memory3.states) > 100: 
                    ppo3.update(memory3)
                    memory3.clear_memory()
                timestep = 0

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
        if save_gif and ep%1000==0:
            print('Episode: {}\tReward: {}\tStep: {}'.format(ep, int(ep_reward),stepCount))
            gif_filename = f"{directory}ppo_bomb_ep{ep}.gif"
            frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
            imageio.mimsave(gif_filename, frames_cleaned, fps=3)
            print(f"✅ GIF saved: {gif_filename}")
    plotGraph(reward_log, success_log, heatmap, log_interval,directory,'ppo_cut',show=True)
    print("done")


#训练ppo时只输入附近bomb的状态
def cutTrain(train_episode=max_episodes,grid_size=7,num_bombs=5,bomb_move=0.5,padding_size=padding_size,load_net=False):
# def cutTrain(train_episode=max_episodes,grid_size=50,num_bombs=25,bomb_move=0.5,padding_size=padding_size,load_net=False,chase_range=):
    print("start cutTrain")
    env = BombEscapeEnv(grid_size=grid_size,num_bombs=num_bombs,bomb_move=bomb_move)
    # env = BombEscapeEnv(grid_size=grid_size,num_bombs=num_bombs,bomb_move=bomb_move,chase_range=chase_range)
    global DIR
    DIR = create_dir(DIR)
    state_dim = (1+padding_size*2)**2
    # state_dim = (1+padding_size*2)**2+2
    action_dim = env.action_space.n
   

    if random_seed:
        torch.manual_seed(random_seed)
        env.reset()


    memory = Memory()
    ppo = PPO(state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size)
    if load_net:
        directory =  './ppo/logs/bigNet/'
        filename = 'PPO.pth'
        ppo.policy.load_state_dict(torch.load(directory+filename))
        ppo.policy_old.load_state_dict(torch.load(directory+filename))
    # rnd = RNDModel(state_dim).to(device) #RND
    # intrinsic_reward_coef = 0.05 #RND


    # logging variables
    running_reward = 0
    avg_length = 0
    timestep = 0


    reward_log = []
    success_log = []
    success_count=0
    grid_size = env.grid_size
    heatmap = np.zeros((grid_size, grid_size))
    episode_num=0

    #只管右下
    # def _trimState(x,y,state):
    #     end = len(state)
    #     map = np.zeros((1+padding_size*2, 1+padding_size*2))
    #     for even in range(2,end,2):
    #         state[even] -= x
    #         state[even+1] -= y
    #         if state[even] in range(1+padding_size*2) and state[even+1] in range(1+padding_size*2):  
    #             map[state[even],state[even+1]] = 1
    #     return np.concatenate((map.flatten(), [x,y]))
     
    #周围一圈
    def _trimState(x,y,state):
        end = len(state)
        map = np.zeros((1+padding_size*2, 1+padding_size*2))
        for even in range(2,end,2):
            state[even] -= x
            state[even+1] -= y
            if abs(state[even]) in range(1+padding_size) and abs(state[even+1]) in range(1+padding_size):  
                map[state[even]+padding_size,state[even+1]+padding_size] = 1
        # return np.concatenate((map.flatten(), [x,y]))
        return map.flatten()



    # training loop
    for i_episode in range(1, train_episode+1):
        # if i_episode == 5000:
        #     env.close()
        #     env = BombEscapeEnv(bomb_move=0.5)
        state, _ = env.reset()
        x, y = env.player_pos
        state = _trimState(x,y,state)
        frames = []
        if save_gif and i_episode%1000==0:
            frame=env.render()
            frames.append(frame)
        for t in range(max_timesteps):
            timestep += 1

            # Running policy_old:
            action = ppo.policy_old.act(state, memory)
            state, reward, done, truncated, _ = env.step(action)
            x, y = env.player_pos
            state = _trimState(x,y,state)
            if save_gif and i_episode%1000==0:
                frame=env.render()
                frames.append(frame)

            #记录到heatmap
            heatmap[x, y] += 1

            # # RND intrinsic reward 计算
            # state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
            # intrinsic_reward = rnd(state_tensor).item()
            # reward = reward + intrinsic_reward_coef * intrinsic_reward
            
            # Saving reward and is_terminal:
            memory.rewards.append(reward)
            memory.is_terminals.append(done)
            # update if its time
            if timestep % update_timestep == 0:
                ppo.update(memory)  #每update_timestep收集的数据会训练k_epoch次
                # rnd.update(torch.stack(memory.states).to(device).float())  #RND
                memory.clear_memory()
                timestep = 0

            running_reward += reward
            if done:
                episode_num += 1
                if env.player_pos == env.goal_pos:
                    success_count += 1
                break

        avg_length += t


        # logging
        if i_episode % log_interval == 0:
            avg_length = int(avg_length/log_interval)
            running_reward = int((running_reward/log_interval))
            running_success = int((success_count*100/(episode_num+1)))
            print(f"✅成功率: {running_success}%")
            reward_log.append(running_reward)
            success_log.append(running_success)
            success_count=0
            episode_num=0
            print('Episode {} \t avg length: {} \t reward: {}'.format(i_episode, avg_length, running_reward))
            running_reward = 0
            avg_length = 0
        if i_episode % 2000 == 0:
            torch.save(ppo.policy.state_dict(), '{}PPO.pth'.format(DIR))
        if save_gif and i_episode%1000==0:
            gif_filename = f"{DIR}ppo_cutTrain_ep{i_episode}.gif"
            frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
            imageio.mimsave(gif_filename, frames_cleaned, fps=3)
            print(f"✅ GIF saved: {gif_filename}")

    if plot:
      plotGraph(reward_log, success_log, heatmap, log_interval,DIR,'ppo')
    
    print("done")


def cutTrainTest(test_episode=max_episodes,grid_size=7,num_bombs=5,bomb_move=0.5):
    print("start cutTrainTest")
    env = BombEscapeEnv(grid_size=grid_size,num_bombs=num_bombs,bomb_move=bomb_move)
    directory =  './ppo/logs/cutTrainTest/'
    filename = 'PPO.pth'
    state_dim = (1+padding_size*2)**2
    # state_dim = (1+padding_size*2)**2+2
    action_dim = env.action_space.n
   

    if random_seed:
        torch.manual_seed(random_seed)
        env.reset()


    memory = Memory()
    ppo = PPO(state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size,attention_type=None)
    ppo.policy_old.load_state_dict(torch.load(directory+filename))

    # logging variables
    running_reward = 0
    avg_length = 0
    timestep = 0


    reward_log = []
    success_log = []
    success_count=0
    grid_size = env.grid_size
    heatmap = np.zeros((grid_size, grid_size))
    episode_num=0

    def _trimState(x,y,state):
        end = len(state)
        map = np.zeros((1+padding_size*2, 1+padding_size*2))
        for even in range(2,end,2):
            state[even] -= x
            state[even+1] -= y
            if state[even] in range(1+padding_size*2) and state[even+1] in range(1+padding_size*2):  
                map[state[even],state[even+1]] = 1
        # return np.concatenate((map.flatten(), [x,y]))
        return map.flatten()



    # training loop
    for i_episode in range(1, test_episode+1):
        state, _ = env.reset()
        x, y = env.player_pos
        state = _trimState(x,y,state)
        frames = []
        if save_gif and i_episode%1000==0:
            frame=env.render()
            frames.append(frame)
        for t in range(max_timesteps):
            timestep += 1

            # Running policy_old:
            action = ppo.policy_old.act(state, memory)
            state, reward, done, truncated, _ = env.step(action)
            x, y = env.player_pos
            state = _trimState(x,y,state)
            if save_gif and i_episode%1000==0:
                frame=env.render()
                frames.append(frame)

            #记录到heatmap
            heatmap[x, y] += 1
        

            memory.clear_memory()


            running_reward += reward
            if done:
                episode_num += 1
                if env.player_pos == env.goal_pos:
                    success_count += 1
                break

        avg_length += t


        # logging
        if i_episode % log_interval == 0:
            avg_length = int(avg_length/log_interval)
            running_reward = int((running_reward/log_interval))
            running_success = int((success_count*100/(episode_num+1)))
            print(f"✅成功率: {running_success}%")
            reward_log.append(running_reward)
            success_log.append(running_success)
            success_count=0
            episode_num=0
            print('Episode {} \t avg length: {} \t reward: {}'.format(i_episode, avg_length, running_reward))
            running_reward = 0
            avg_length = 0
        if save_gif and i_episode%1000==0:
            gif_filename = f"{directory}ppo_cutTrainTest_{grid_size}grid_{num_bombs}bomb_{bomb_move}prob_ep{i_episode}.gif"
            frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
            imageio.mimsave(gif_filename, frames_cleaned, fps=3)
            print(f"✅ GIF saved: {gif_filename}")

    if plot:
      plotGraph(reward_log, success_log, heatmap, log_interval,directory,'ppo')
    
    print("done")
  



def logicTrain(train_episode=10000, grid_size=7, num_bombs=5, bomb_move=0.5):
    import random
    import imageio
    import numpy as np

    print("start logicTrain")
    env = BombEscapeEnv(grid_size=grid_size, num_bombs=num_bombs, bomb_move=bomb_move)
    global DIR
    DIR = create_dir(DIR)

    reward_log = []
    success_log = []
    heatmap = np.zeros((grid_size, grid_size))
    success_count = 0
    episode_num = 0

    # 全局随机选择计数（等价于 window.__ai_random_choice_count）
    global heuristic_random_choice_count
    try:
        heuristic_random_choice_count += 0
    except NameError:
        heuristic_random_choice_count = 0

    def is_cell_dangerous(px, py, tx, ty):
        """
        判断目标格 (tx,ty) 是否在玩家 (px,py) 的危险集合中。
        危险集合规则与 Mode4AI 一致：
          - 四方向距离为1 或 为2
          - 四个对角（dx=±1, dy=±1）
        坐标系： (x,y) = (row, col)
        """
        dx = tx - px
        dy = ty - py
        # 四方向距离 1
        if (abs(dx) == 1 and dy == 0) or (dx == 0 and abs(dy) == 1):
            return True
        # 四方向距离 2
        if (abs(dx) == 2 and dy == 0) or (dx == 0 and abs(dy) == 2):
            return True
        # 四个对角方向距离 1
        if abs(dx) == 1 and abs(dy) == 1:
            return True
        return False

    # 注意：这里的 dir_map 已改为与 env 使用的坐标一致：
    # 坐标 (x,y) = (row, col)，x 变动表示上下（up -> -1），y 变动表示左右（left -> -1）
    def check_survival(snapshot, dir_name):
        dir_map = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}
        dx, dy = dir_map[dir_name]
        px, py = snapshot["player"]
        nx, ny = px + dx, py + dy
        # 边界检查（移动会越界则视为不安全）
        if nx < 0 or nx >= snapshot["rows"] or ny < 0 or ny >= snapshot["cols"]:
            # debug 信息由上层 decide 打印，这里只返回 False
            return False
        for (mx, my) in snapshot["monsters"]:
            if is_cell_dangerous(nx, ny, mx, my):
                return False
        return True

    def decide(snapshot, verbose=False):
        """
        基于 Mode4AI 的策略做决策：
         - 遍历四个方向（up/down/left/right）
         - 对每个方向做越界检查与存活检查
         - 在安全动作中按曼哈顿距离到目标排序，优先选择最短的
         - 若没有安全动作则随机选择一个方向，并计数
        """
        
        px, py = snapshot["player"]
        gx, gy = snapshot["goal"]
        directions = ['up', 'down', 'left', 'right']
        dir_map = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}

        safe_acts = []

        for dir_name in directions:
            dx, dy = dir_map[dir_name]
            nx, ny = px + dx, py + dy

            # 越界检查（移动越界则视为不安全）
            if nx < 0 or nx >= snapshot["rows"] or ny < 0 or ny >= snapshot["cols"]:
                if verbose:
                    print(f"🔍 检查方向 {dir_name}: 新位置 ({nx},{ny}) 越界，视为不安全")
                continue

            is_safe = check_survival(snapshot, dir_name)
            dist = abs(nx - gx) + abs(ny - gy)
            if verbose:
                print(f"🔍 检查方向 {dir_name}: 新位置 ({nx},{ny}) 安全={is_safe} 距目标={dist}")
            if is_safe:
                safe_acts.append({'dir': dir_name, 'dist': dist, 'nx': nx, 'ny': ny})

        # 决策逻辑（与 Mode4AI 保持一致）
        if len(safe_acts) == 1:
            action_dir = safe_acts[0]['dir']
            if verbose:
                print(f"✅ 仅有一个安全方向: {action_dir}（优先保证存活）")
        elif len(safe_acts) > 1:
            safe_acts.sort(key=lambda a: a['dist'])
            action_dir = safe_acts[0]['dir']
            if verbose:
                print(f"🚶 多个安全方向，选择最靠近目标的: {action_dir}")
        else:
            action_dir = random.choice(directions)
            # 累计随机次数
            global heuristic_random_choice_count  # 使用外层定义的全局计数
            heuristic_random_choice_count += 1
            if verbose:
                print(f"⚠️ 无安全方向，随机选择: {action_dir}（累计随机次数: {heuristic_random_choice_count}）")

        return action_dir

    # ---- 主循环 ----
    for i_episode in range(1, train_episode + 1):
        state, _ = env.reset()
        frames = []
        if save_gif and i_episode % 100 == 0:
            frames.append(env.render())

        for t in range(max_timesteps):
            # 取环境快照
            px, py = env.player_pos  # [x, y] = [row, col]
            gx, gy = env.goal_pos
            # 尝试取炸弹坐标（列表内元素也是 [x, y]）
            monsters = list(env.bombs)

            snapshot = {
                "player": (px, py),
                "goal": (gx, gy),
                "monsters": monsters,
                "rows": env.grid_size,
                "cols": env.grid_size,
            }

            # 决策动作（verbose=True 会打印 Mode4 风格的调试输出）
            dir_choice = decide(snapshot, verbose=False)

            # 将方向转为动作索引（与 BombEscapeEnv.step 中的映射一致）
            dir_to_action = {"up": 0, "down": 1, "left": 2, "right": 3}
            action = dir_to_action[dir_choice]

            # 执行动作
            state, reward, done, truncated, _ = env.step(action)
            x, y = env.player_pos
            heatmap[x, y] += 1

            if save_gif and i_episode % 100 == 0:
                frames.append(env.render())

            if done:
                episode_num += 1
                if env.player_pos == env.goal_pos:
                    success_count += 1
                break

        if i_episode % log_interval == 0:
            # 注意：episode_num 可能为0（极端情况），避免除以0
            denom = (episode_num if episode_num > 0 else 1)
            success_rate = int(success_count * 100 / denom)
            print(f"✅ Episode {i_episode}, 成功率: {success_rate}%")
            success_log.append(success_rate)
            success_count = 0
            episode_num = 0

        if save_gif and i_episode % 100 == 0:
            gif_filename = f"{DIR}heuristic_ep{i_episode}.gif"
            frames_cleaned = [np.squeeze(f) for f in frames]
            imageio.mimsave(gif_filename, frames_cleaned, fps=3)
            print(f"🎞 GIF saved: {gif_filename}")

    if plot:
        plotGraph([], success_log, heatmap, log_interval, DIR, 'heuristic')

    print("done")



# def logicTrain(train_episode=max_episodes,grid_size=7,num_bombs=5,bomb_move=0.5):
#     print("start logicTrain")
#     # env = BombEscapeEnv(grid_size=grid_size,num_bombs=num_bombs,bomb_move=bomb_move)
#     env = BombEscapeEnv(grid_size=grid_size,num_bombs=num_bombs,bomb_move=bomb_move)
#     global DIR
#     DIR = create_dir(DIR)
#     # state_dim = (1+padding_size*2)**2
#     # state_dim = (1+padding_size*2)**2+2
#     # action_dim = env.action_space.n
   

#     if random_seed:
#         torch.manual_seed(random_seed)
#         env.reset()


#     # memory = Memory()
#     # ppo = PPO(state_dim, action_dim, n_latent_var, lr, betas, gamma, K_epochs, eps_clip,padding_size)
#     # if load_net:
#     #     directory =  './ppo/logs/bigNet/'
#     #     filename = 'PPO.pth'
#     #     ppo.policy.load_state_dict(torch.load(directory+filename))
#     #     ppo.policy_old.load_state_dict(torch.load(directory+filename))
#     # rnd = RNDModel(state_dim).to(device) #RND
#     # intrinsic_reward_coef = 0.05 #RND


#     # logging variables
#     running_reward = 0
#     avg_length = 0
#     timestep = 0


#     reward_log = []
#     success_log = []
#     success_count=0
#     grid_size = env.grid_size
#     heatmap = np.zeros((grid_size, grid_size))
#     episode_num=0

#     #只管右下
#     # def _trimState(x,y,state):
#     #     end = len(state)
#     #     map = np.zeros((1+padding_size*2, 1+padding_size*2))
#     #     for even in range(2,end,2):
#     #         state[even] -= x
#     #         state[even+1] -= y
#     #         if state[even] in range(1+padding_size*2) and state[even+1] in range(1+padding_size*2):  
#     #             map[state[even],state[even+1]] = 1
#     #     return np.concatenate((map.flatten(), [x,y]))
     
#     #周围一圈
#     def _trimState(x,y,state):
#         end = len(state)
#         map = np.zeros((1+padding_size*2, 1+padding_size*2))
#         for even in range(2,end,2):
#             state[even] -= x
#             state[even+1] -= y
#             if abs(state[even]) in range(1+padding_size) and abs(state[even+1]) in range(1+padding_size):  
#                 map[state[even]+padding_size,state[even+1]+padding_size] = 1
#         # return np.concatenate((map.flatten(), [x,y]))
#         return map.flatten()



#     # training loop
#     for i_episode in range(1, train_episode+1):
#         state, _ = env.reset()
#         x, y = env.player_pos
#         state = _trimState(x,y,state)
#         frames = []
#         if save_gif and i_episode%1000==0:
#             frame=env.render()
#             frames.append(frame)
#         for t in range(max_timesteps):
#             timestep += 1

#             # Running policy_old:
#             action = ppo.policy_old.act(state, memory)
#             state, reward, done, truncated, _ = env.step(action)
#             x, y = env.player_pos
#             state = _trimState(x,y,state)
#             if save_gif and i_episode%1000==0:
#                 frame=env.render()
#                 frames.append(frame)

#             #记录到heatmap
#             heatmap[x, y] += 1

#             # # RND intrinsic reward 计算
#             # state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
#             # intrinsic_reward = rnd(state_tensor).item()
#             # reward = reward + intrinsic_reward_coef * intrinsic_reward
            
#             # Saving reward and is_terminal:
#             memory.rewards.append(reward)
#             memory.is_terminals.append(done)
#             # update if its time
#             if timestep % update_timestep == 0:
#                 ppo.update(memory)  #每update_timestep收集的数据会训练k_epoch次
#                 # rnd.update(torch.stack(memory.states).to(device).float())  #RND
#                 memory.clear_memory()
#                 timestep = 0

#             running_reward += reward
#             if done:
#                 print(env.player_pos)
#                 episode_num += 1
#                 if env.player_pos == env.goal_pos:
#                     success_count += 1
#                 break

#         avg_length += t


#         # logging
#         if i_episode % log_interval == 0:
#             avg_length = int(avg_length/log_interval)
#             running_reward = int((running_reward/log_interval))
#             running_success = int((success_count*100/(episode_num+1)))
#             print(f"✅成功率: {running_success}%")
#             reward_log.append(running_reward)
#             success_log.append(running_success)
#             success_count=0
#             episode_num=0
#             print('Episode {} \t avg length: {} \t reward: {}'.format(i_episode, avg_length, running_reward))
#             running_reward = 0
#             avg_length = 0
#         if i_episode % 2000 == 0:
#             torch.save(ppo.policy.state_dict(), '{}PPO.pth'.format(DIR))
#         if save_gif and i_episode%1000==0:
#             gif_filename = f"{DIR}ppo_cutTrain_ep{i_episode}.gif"
#             frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
#             imageio.mimsave(gif_filename, frames_cleaned, fps=3)
#             print(f"✅ GIF saved: {gif_filename}")

#     if plot:
#       plotGraph(reward_log, success_log, heatmap, log_interval,DIR,'ppo')
    
#     print("done")
