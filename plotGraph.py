import matplotlib.pyplot as plt
import seaborn as sns


def plotGraph(reward_log, success_log, heatmap, log_interval,DIR,name,show=True):
    plt.plot(reward_log)
    plt.xlabel("Episode (x{} interval)".format(log_interval))
    plt.ylabel("Average Reward")
    plt.title("Reward Progress Curve")
    plt.grid(True)
    plt.savefig(f"{DIR}{name}_reward_curve.png")  # 保存奖励曲线
    if show:
        plt.show()
    plt.clf()


    plt.plot(success_log)
    plt.xlabel("Episode (x{} interval)".format(log_interval))
    plt.ylabel("Average Success")
    plt.title("Success Progress Curve")
    plt.grid(True)
    plt.savefig(f"{DIR}{name}_success_curve.png")  # 保存成功率曲线
    if show:
        plt.show()
    plt.clf()

    
    # plt.figure(figsize=(6, 6))
    # sns.heatmap(heatmap, cmap="Reds", linewidths=0.5, linecolor='gray', square=True, annot=True)
    # plt.title("Agent Movement Heatmap")
    # plt.xlabel("Y")
    # plt.ylabel("X")
    # plt.savefig(f"{DIR}{name}_heatmap.png")  # 保存热力图
    # if show:
    #     plt.show()
    # plt.clf()