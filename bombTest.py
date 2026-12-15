import numpy as np
from bomb import BombEscapeEnv
import imageio

env = BombEscapeEnv(grid_size=10, num_bombs=10, bomb_move=0.5, chase_range=1)
frames=[]

obs=env.reset()
for i in range(100):
  frames.append(env.render())  # 收集每一帧图像
  action=np.random.randint(0, 5)
  next_obs, reward, terminated, truncated, info = env.step(action)
  print(f"step {i} reward {reward}")
  obs = next_obs
  if terminated:
    frames.append(env.render())
    break
    # 保存为 GIF 动画（需要安装 imageio）
frames_cleaned = [np.squeeze(f) for f in frames]  # 移除单一维度，比如 (1, 600, 400, 3) → (600, 400, 3)
imageio.mimsave("bomb.gif", frames_cleaned, fps=2)

def baseline():
  success_count = 0
  episode_count = 0
  for i in range(10000):
    obs=env.reset()
    for j in range(100):
      action=np.random.randint(0, 5)
      next_obs, reward, terminated, truncated, info = env.step(action)
      if terminated == True:
        if env.player_pos == env.goal_pos:
          success_count += 1
        episode_count += 1
        break
  print(f"✅不训练成功率为{success_count * 100 / (episode_count + 1)}%")

# baseline()