import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bomb import BombEscapeEnv
# from bombOrigin import BombEscapeEnv
from train import course,cut, cutBehaviorCloning,thousandTest, cutStep, cutTrain, cutTrainTest, logicTrain

# env = BombEscapeEnv(grid_size=100, num_bombs=1000,bomb_move=0.5,chase_range=0)
# env = BombEscapeEnv(grid_size=100, num_bombs=1000,bomb_move=0.5)
# env = BombEscapeEnv(grid_size=100, num_bombs=100,bomb_move=0.5,chase_range=0)


cut_size = 3
directory=f'./ppo/logs/{cut_size}/'

# course(course_name=f'cut1{cut_size}',step=0, train_episode=10000, grid_size=cut_size, num_bombs=1, bomb_move=0.5, pretrain=False)
# course(course_name=f'acut{cut_size}',step=0, train_episode=10000, grid_size=cut_size, num_bombs=2, bomb_move=0.5, pretrain=False)

# cut(env=env, directory=directory,cut_size = cut_size)
# cutBehaviorCloning(env=env, directory=directory,cut_size = cut_size)
# cutStep(env=env).
cutTrain(train_episode=10000,grid_size=100,num_bombs=100,bomb_move=0.5,padding_size=3,load_net=True)
# cutTrain(train_episode=20000,grid_size=100,num_bombs=50,bomb_move=0.5,padding_size=20,load_net=True,chase_range=0)
#给网络多加2层，padding_size=10效果一般

# cutTrainTest(test_episode=10000,grid_size=14,num_bombs=10,bomb_move=0.5)

# thousandTest(env=env, directory=directory)



# course(course_name=f'cut{cut_size}',step=0, train_episode=10000, grid_size=7, num_bombs=5, bomb_move=0.5, pretrain=True)

# logicTrain(train_episode=10000, grid_size=30, num_bombs=30, bomb_move=0.5)