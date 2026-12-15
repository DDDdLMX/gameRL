from train import course
import time
import matplotlib.pyplot as plt

pretrain = int(input("是否有提前训练好的: "))
course_name = input("输入流程名字: ")
couse_dir = '{}.txt'.format(course_name)
step = 0
all_logs=[]
labels=[]


with open(couse_dir, "r") as file:
    for line in file:
        # 去除前后空白字符，并按空格分割
        parts = line.strip().split()
        if len(parts) != 5:
            continue  # 或 raise ValueError("参数数量不对")
        # 分别解析为不同类型的参数
        step_name = parts[0]  # 例如学习率
        train_episode = int(parts[1])    # 例如迭代次数
        grid_size = int(parts[2])    # 例如环境参数
        num_bombs = int(parts[3]) 
        bomb_move = float(parts[4]) 
        # 打印或使用参数
        print(f"开始{step_name}: {train_episode}次, {grid_size}x{grid_size}的网格, {num_bombs}个炸弹, {bomb_move}概率移动")
        success_log = course(course_name,step, train_episode, grid_size, num_bombs, bomb_move, pretrain)
        all_logs.append(success_log)
        labels.append(f"{grid_size}x{grid_size}grid, {num_bombs}bomb, {bomb_move}move")
        step += 1
        print(f"✅{step_name}完成")
        time.sleep(60*train_episode/10000)
    for log, name in zip(all_logs, labels):
        plt.plot(log, label=name)

    plt.xlabel("Episode (x50 interval)")
    plt.ylabel("Average Success")
    plt.title("Success Progress Curve")
    plt.grid(True)
    plt.legend()
    plt.savefig(f"{course_name}_success_curve.png")
    plt.show()
    
   