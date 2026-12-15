import os

def create_dir(DIR):
    user_input = input("请输入log：")
    # 合并路径
    DIR = f"{DIR}{user_input}/"
    # 创建目录（如果不存在）
    os.makedirs(DIR, exist_ok=True)
    print(f"已创建目录: {DIR}")
    return DIR