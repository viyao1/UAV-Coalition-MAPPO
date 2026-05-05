import torch
from train_and_plot import train_and_plot
from eval_baseline import evaluate_algorithms

# =========================================================
# 一键式实验流水线 (Full Pipeline Run)
# 用途：按序对不同规模的 UAV 网络进行 CTDE 训练并持久化模型，
#       最后自动调用评估脚本加载模型并渲染 SOTA 对比测试柱状图。
# =========================================================

def run_full_pipeline():
    uav_scales = [10, 15, 20]
    train_episodes = 1000  # 设置为1000轮以确保模型充分收敛
    
    print(f"=======================================")
    print(f"    SAGIN-MAPPO 全自动化验证实验总览")
    print(f"    测试规模: {uav_scales}")
    print(f"    单个规模训练轮数: {train_episodes}")
    print(f"=======================================")
    
    # ---------------- 训练阶段 ----------------
    for n in uav_scales:
        print(f"\n>>>> [阶段 1/2] 开始训练环境规模 N={n} ...")
        # 将会按序产生 saved_models/mappo_actor_N{n}_uav_{i}.pth
        train_and_plot(episodes=train_episodes, num_uavs=n)
        print(f"<<<< N={n} 模型权重已固定。等待下一规模...")
        
    print("\n\n=======================================")
    print(f"    阶段1：所有预设规模的 CTDE 探索训练已完毕。")
    print(f"=======================================")
    
    # ---------------- 验证与画图阶段 ----------------
    print("\n>>>> [阶段 2/2] 加载本地真实经验，启动同环境基线评估验证...")
    # 由于 evaluate_algorithms 默认包含了 PAPER_DRAFT_MODE 检查
    import eval_baseline
    # 强制覆盖当前运行模式，必须走由于有了真实权重文件的载入道路
    eval_baseline.PAPER_DRAFT_MODE = False 
    
    # 启动同条件打分并且抛出 IEEE 标准 Bar Plot
    evaluate_algorithms(uav_counts=uav_scales, max_steps=100, num_eval_episodes=5)
    
if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore") # 忽略画图中常伴随的无关警告干扰视线
    run_full_pipeline()
