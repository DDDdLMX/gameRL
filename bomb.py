import gym
from gym import spaces
import numpy as np
from PIL import Image, ImageDraw
import os
import math

class BombEscapeEnv(gym.Env):
    def __init__(self, grid_size=7, num_bombs=5,bomb_move=0.5,chase_range=1):
        super().__init__()
        self.grid_size = grid_size
        self.num_bombs = num_bombs
        self.bomb_move = bomb_move
        self.chase_range = chase_range

        # 获取当前文件所在目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        assets_dir = os.path.join(current_dir, "assets")
        
        self.player_imgs = {
            "up": Image.open(os.path.join(assets_dir, "elf_up.png")).resize((70, 70)).convert("RGBA"),
            "down": Image.open(os.path.join(assets_dir, "elf_down.png")).resize((70, 70)).convert("RGBA"),
            "left": Image.open(os.path.join(assets_dir, "elf_left.png")).resize((70, 70)).convert("RGBA"),
            "right": Image.open(os.path.join(assets_dir, "elf_right.png")).resize((70, 70)).convert("RGBA"),
        }
        self.player_dir = "down"

        # 玩家动作：上下左右+等待
        self.action_space = spaces.Discrete(5)
        # 观察空间：玩家位置 + 炸弹位置
        # [grid_size, grid_size, grid_size, grid_size, ..., grid_size, grid_size]  玩家位置(2) + 炸弹位置(num_bombs * 2)
        self.observation_space = spaces.MultiDiscrete([grid_size] * (2 + 2 * num_bombs))


        self.reset()

    def reset(self, seed=None, options=None):
        self.player_pos = [0, 0]
        self.visited_map = np.zeros((self.grid_size, self.grid_size), dtype=bool)
        self.goal_pos = [self.grid_size - 1, self.grid_size - 1]
        

        self.bombs = []
        self.bombs_chase = []
        while len(self.bombs) < self.num_bombs:
            pos =self.np_random.integers(0, self.grid_size, size=2).tolist()
            if pos not in self.bombs and pos != self.player_pos and pos != self.goal_pos:
                self.bombs.append(pos)
                self.bombs_chase.append(False)

        return self._get_obs(), {}


   

    def step(self, action):
        # 炸弹移动
        x, y = self.player_pos
        prev_dist = self._manhattan(self.goal_pos)
        actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        for i, bomb in enumerate(self.bombs):
            a,b=bomb
            if abs(a-x)<=self.chase_range and abs(b-y)<=self.chase_range:
                self.bombs_chase[i] = True
            # else:
            #     bomb_chase[i] = False #如果不在范围内就不追
            if self.bombs_chase[i]:
                # if (a-x)>=0 and (b-y)<0:
                #     dx, dy =actions[self.np_random.choice([0, 3])]
                # elif (a-x)>0 and (b-y)>=0:
                #     dx, dy = actions[self.np_random.choice([0, 2])]
                #     print("")
                # elif (a-x)<=0 and (b-y)<0:
                #     dx, dy =actions[self.np_random.choice([1,3])]
                # else:
                #     dx, dy =actions[self.np_random.choice([1,2])]
                if abs(a-x)>=abs(b-y):
                    if a-x>=0:
                        dx, dy =actions[0]
                    else:
                        dx, dy =actions[1]
                else:
                    if b-y>=0:
                        dx, dy =actions[2]
                    else:
                        dx, dy =actions[3]
            else:
                dx, dy = actions[self.np_random.integers(0, 4)]
            new_x = np.clip(bomb[0] + dx, 0, self.grid_size - 1)
            new_y = np.clip(bomb[1] + dy, 0, self.grid_size - 1)

            if [new_x, new_y] != self.goal_pos and self.np_random.integers(0,int(1/self.bomb_move)) and not self.bombs_chase[i]:
                bomb[0], bomb[1] = new_x, new_y
            elif [new_x, new_y] != self.goal_pos and self.bombs_chase[i]:
                bomb[0], bomb[1] = new_x, new_y

        # 玩家移动
        if action == 0 and x > 0:
            x -= 1
            self.player_dir = "up"
        elif action == 1 and x < self.grid_size - 1:
            x += 1
            self.player_dir = "down"
        elif action == 2 and y > 0:
            y -= 1
            self.player_dir = "left"
        elif action == 3 and y < self.grid_size - 1:
            y += 1
            self.player_dir = "right"

        self.player_pos = [x, y]
        curr_dist = self._manhattan(self.goal_pos)



        # 奖励逻辑
        reward = 0
        # reward = prev_dist - curr_dist
        done = False
        if self.player_pos == self.goal_pos:
            reward += 100
            done = True
        elif self.player_pos in self.bombs:
            reward -= curr_dist
            # reward -= 50
            done = True


        return self._get_obs(), reward, done, False, {}

    def _get_obs(self):
        obs = self.player_pos + sum(self.bombs, [])
        return np.array(obs, dtype=self.observation_space.dtype)


    def render(self, mode="rgb_array"):
        size = 100  # 每格像素大小
        img_size = self.grid_size * size
        img = Image.new("RGB", (img_size, img_size), "white")
        player_img = self.player_imgs[self.player_dir]
        
        # 获取当前文件所在目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        assets_dir = os.path.join(current_dir, "assets")
        
        goal_img = Image.open(os.path.join(assets_dir, "goal.png")).resize((70, 70)).convert("RGBA")
        bomb_img = Image.open(os.path.join(assets_dir, "bomb.png")).resize((70, 70)).convert("RGBA")
        tile_a = Image.open(os.path.join(assets_dir, "tileA.png")).resize((size, size)).convert("RGBA")
        tile_b = Image.open(os.path.join(assets_dir, "tileB.png")).resize((size, size)).convert("RGBA")
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                pos = (col * size, row * size)
                tile = tile_a if (row + col) % 2 == 0 else tile_b
                img.paste(tile, pos, mask=tile)  # 保留透明度

        draw = ImageDraw.Draw(img)  # 如果还要继续画其他元素


        # 画目标点
        gx, gy = self.goal_pos
        img.paste(goal_img,(gy * size+15, gx * size+15),mask=goal_img)


        # 画炸弹
        for bomb in self.bombs:
            bx, by = bomb
            img.paste(bomb_img,(by * size + 15, bx * size + 15),mask=bomb_img)

        # 画玩家
        px, py = self.player_pos
        img.paste(player_img,(py * size + 15, px * size + 15),mask=player_img)


        # 返回图像帧
        return np.array(img)

    def _manhattan(self, pos2):
        return abs(self.player_pos[0] - pos2[0]) + abs(self.player_pos[1] - pos2[1])
    

