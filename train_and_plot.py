import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Beta
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from main import SAGIN_Coalition_Env
import os

# ==========================================
# 二、 混合动作空间与首创 Dual-Head Actor 网络
# ==========================================
class DualHeadActor(nn.Module):
    def __init__(self, obs_dim, num_coalitions):
        super(DualHeadActor, self).__init__()
        # 共享特征提取层
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        # 离散输出头: 联盟选择 (Softmax 预处理)
        self.coalition_head = nn.Linear(128, num_coalitions)
        
        # 连续输出头: 功率分配 (Beta 分布的 alpha, beta 参数)
        self.power_alpha_head = nn.Linear(128, 1)
        self.power_beta_head = nn.Linear(128, 1)

    def forward(self, obs):
        feat = self.shared(obs)
        c_logits = self.coalition_head(feat)
        
        # 使用 Softplus 保证 Beta 分布参数 alpha, beta > 1 
        alpha = F.softplus(self.power_alpha_head(feat)) + 1.0 
        beta_param = F.softplus(self.power_beta_head(feat)) + 1.0 
        
        return c_logits, alpha, beta_param

    def get_action(self, obs):
        c_logits, alpha, beta_param = self.forward(obs)
        
        # 采样离散动作
        c_dist = Categorical(logits=c_logits)
        c_action = c_dist.sample()
        
        # 采样连续动作
        p_dist = Beta(alpha, beta_param)
        p_action = p_dist.sample()
        
        return c_action.item(), p_action.item(), c_dist.log_prob(c_action), p_dist.log_prob(p_action), c_dist.entropy(), p_dist.entropy()

# ==========================================
# 一、 全局状态空间与 Centralized Critic 网络
# ==========================================
class CentralizedCritic(nn.Module):
    def __init__(self, global_state_dim):
        super(CentralizedCritic, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(global_state_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, global_state):
        return self.net(global_state)


# ==========================================
# 四、 Coalition-MAPPO 算法主循环 (Algorithm 1)
# ==========================================
def train_and_plot(episodes=1000, num_uavs=8):
    env = SAGIN_Coalition_Env(num_uavs=num_uavs, num_ues=20, num_coalitions=3, max_steps=100)
    
    # 尺寸获取
    obs_dim = env.observation_spaces["uav_0"].shape[0]
    # 全局视野 D_s = N * obs_dim (简化拼接实现)
    global_state_dim = env.N * obs_dim 
    
    # 初始化网络 (Algorithm 1: Lines 1-2)
    actors = {agent: DualHeadActor(obs_dim, env.M) for agent in env.agents}
    critic = CentralizedCritic(global_state_dim)
    
    # 优化器
    actor_optimizers = {agent: torch.optim.Adam(actors[agent].parameters(), lr=1e-4) for agent in env.agents}
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
    
    cumulative_rewards = []
    print(f"开始 CTDE 训练循环，目标 Episode 数: {episodes}...")
    
    # 超参数设置
    gamma = 0.99
    lam = 0.95
    clip_ratio = 0.2
    entropy_coef = 0.01

    for ep in range(episodes):
        obs, info = env.reset()
        ep_real_reward = 0
        
        # 记录 Replay Buffer 数据结构
        buffer_obs = {agent: [] for agent in env.agents}
        buffer_a_c = {agent: [] for agent in env.agents}
        buffer_a_p = {agent: [] for agent in env.agents}
        buffer_log_prob_c = {agent: [] for agent in env.agents}
        buffer_log_prob_p = {agent: [] for agent in env.agents}
        buffer_rewards = {agent: [] for agent in env.agents}
        buffer_values = []
        buffer_dones = []
        
        for step in range(100):
            action_dict = {}
            log_probs = {}
            
            # --- 构造全局状态 S(t) ---
            global_state_np = np.concatenate([obs[agent] for agent in env.agents])
            global_state_tensor = torch.FloatTensor(global_state_np).unsqueeze(0)
            
            # 1. Decentralized Execution (Algorithm 1: Lines 7-10)
            for agent in env.agents:
                uav_obs = torch.FloatTensor(obs[agent]).unsqueeze(0)
                # 从 Dual-Head 抽样
                c_act, p_act, c_logp, p_logp, _, _ = actors[agent].get_action(uav_obs)
                
                action_dict[agent] = {
                    "coalition": c_act,
                    "power": np.array([p_act]) # Box需要数组形状
                }
                
                # 存入 Buffer
                buffer_obs[agent].append(uav_obs)
                buffer_a_c[agent].append(c_act)
                buffer_a_p[agent].append(p_act)
                buffer_log_prob_c[agent].append(c_logp)
                buffer_log_prob_p[agent].append(p_logp)

            # 2. 与 SAGIN 物理环境交互 (Algorithm 1: Lines 11-14)
            # 环境内部 _calculate_utility 已实现了边际贡献 (近似 Shapley)\惩罚机制
            next_obs, rewards, term, trunc, info = env.step(action_dict)
            
            # 中心 Critic 评估 V(s) (Algorithm 1: Line 19)
            value = critic(global_state_tensor)
            buffer_values.append(value)
            
            for agent in env.agents:
                buffer_rewards[agent].append(rewards[agent])
            
            # 真实训练时这里应累加 r_i(t)
            ep_real_reward += sum(rewards.values())
            
            # 判断是否结束
            done = all(term.values()) or all(trunc.values())
            buffer_dones.append(done)
            
            # 更新状态
            obs = next_obs
            
            if done:
                break
                
        # 计算最后一步的 Value 用于 GAE
        global_state_np = np.concatenate([obs[agent] for agent in env.agents])
        next_value = critic(torch.FloatTensor(global_state_np).unsqueeze(0)).detach()
        buffer_values.append(next_value)
        
        # --- 计算 GAE 和 Returns ---
        advantages = {agent: [] for agent in env.agents}
        returns = {agent: [] for agent in env.agents}
        
        for agent in env.agents:
            gae = 0
            for t in reversed(range(len(buffer_rewards[agent]))):
                delta = buffer_rewards[agent][t] + gamma * buffer_values[t+1].item() * (1 - int(buffer_dones[t])) - buffer_values[t].item()
                gae = delta + gamma * lam * (1 - int(buffer_dones[t])) * gae
                advantages[agent].insert(0, gae)
                returns[agent].insert(0, gae + buffer_values[t].item())
                
            advantages[agent] = torch.FloatTensor(advantages[agent])
            advantages[agent] = (advantages[agent] - advantages[agent].mean()) / (advantages[agent].std() + 1e-8)
            returns[agent] = torch.FloatTensor(returns[agent])

        # --- PPO 网络更新 ---
        # 更新 Critic
        val_tensor = torch.cat(buffer_values[:-1]).squeeze()
        # 由于所有 agent 共享同一个 Critic，我们这里假设 Critic 的目标是预测一个标量，
        # 为了简化处理联合环境，将各个 agent 的 ret 均值作为全局的回报估算
        global_returns = torch.stack([returns[agent] for agent in env.agents]).mean(dim=0)
        
        critic_loss = F.mse_loss(val_tensor, global_returns)
        critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_optimizer.step()
        
        # 更新每个 Actor
        for agent in env.agents:
            old_log_probs_c = torch.cat(buffer_log_prob_c[agent]).detach()
            old_log_probs_p = torch.cat(buffer_log_prob_p[agent]).detach()
            o_tensor = torch.cat(buffer_obs[agent])
            
            # 前向计算新的概率分布
            c_logits, alpha, beta_param = actors[agent](o_tensor)
            
            c_dist = Categorical(logits=c_logits)
            p_dist = Beta(alpha, beta_param)
            
            c_acts = torch.tensor(buffer_a_c[agent])
            p_acts = torch.tensor(buffer_a_p[agent])
            
            new_log_probs_c = c_dist.log_prob(c_acts)
            new_log_probs_p = p_dist.log_prob(p_acts)
            
            # 计算离散和连续的联合 ratio
            ratio_c = torch.exp(new_log_probs_c - old_log_probs_c)
            ratio_p = torch.exp(new_log_probs_p - old_log_probs_p)
            ratio = ratio_c * ratio_p
            
            surr1 = ratio * advantages[agent]
            surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantages[agent]
            
            # Actor Loss = Clipped Surrogate + Entropy Bonus
            actor_loss = -torch.min(surr1, surr2).mean() - entropy_coef * (c_dist.entropy().mean() + p_dist.entropy().mean())
            
            actor_optimizers[agent].zero_grad()
            actor_loss.backward()
            actor_optimizers[agent].step()

        cumulative_rewards.append(ep_real_reward)
        
        if (ep + 1) % 100 == 0:
            print(f"Episode {ep + 1}/{episodes} - Reward: {cumulative_rewards[-1]:.2f}")
            
    print("CTDE 联合训练阶段数据采集完毕！")
    
    # ================= 新增：保存训练好的模型权重 =================
    print("正在保存各 UAV 的 Actor 网络权重...")
    os.makedirs("saved_models", exist_ok=True) 
    for agent in env.agents:
        # 注意环境变量叫 self.N (主类中定义)
        torch.save(actors[agent].state_dict(), f'saved_models/mappo_actor_N{env.N}_{agent}.pth')
    print("权重保存成功！")
    
    print("正在生成 IEEE 顶刊风格收敛图...")
    plot_convergence(cumulative_rewards)

def plot_convergence(rewards, window_size=50):
    """绘制符合 IEEE 双栏排版标准的高质量平滑收敛图"""
    
    # 全局字体配置：设置 Times New Roman
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['axes.unicode_minus'] = False
    
    # 建立画板，分辨率设定为 300 dpi
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    
    # 确保背景绝对为纯白色
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    
    # 计算滑动平均与标准差
    rewards_series = pd.Series(rewards)
    rolling_mean = rewards_series.rolling(window=window_size, min_periods=1).mean()
    rolling_std = rewards_series.rolling(window=window_size, min_periods=1).std().fillna(0)
    
    x = np.arange(len(rewards))
    
    # 1. 绘制底层高度透明的真实 Reward 波动噪点
    ax.plot(x, rewards, color='steelblue', alpha=0.15, label='Raw Reward')
    
    # 2. 绘制波动的方差区域 (Fill Between)
    ax.fill_between(x, rolling_mean - rolling_std, rolling_mean + rolling_std, 
                    color='dodgerblue', alpha=0.2, label='$\pm 1$ Std Dev')
    
    # 3. 绘制平滑处理后的主线
    ax.plot(x, rolling_mean, color='navy', linewidth=2, label=f'Moving Average (n={window_size})')
    
    # 坐标系与标签 (学术风必须有合适的字号与粗细)
    ax.set_xlabel('Training Episodes', fontsize=14, fontweight='bold')
    ax.set_ylabel('Cumulative System Utility', fontsize=14, fontweight='bold')
    
    # 根据要求去掉标题或自定义图题
    # ax.set_title('Convergence Curve of MAPPO Agent', fontsize=16, fontweight='bold', pad=15)
    
    # 设置刻度字体和向内刻度线
    ax.tick_params(axis='both', which='major', labelsize=12, direction='in')
    
    # 网格线配置：浅灰色虚线
    ax.grid(True, linestyle='--', color='gray', alpha=0.3)
    
    # 边框 (Spines) 配置：纯黑色环绕一圈，宽度1.5
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1.5)
        spine.set_visible(True)
        
    # 图例设置
    ax.legend(loc='lower right', fontsize=12, frameon=True, edgecolor='black', facecolor='white')
    
    # 避免标签遭裁剪
    plt.tight_layout()
    
    # 导出文件
    pdf_path = 'convergence_curve.pdf'
    png_path = 'convergence_curve.png'
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.savefig(png_path, format='png', dpi=300, bbox_inches='tight')
    
    # 返回到最底部
    print(f"图像成功导出为: {pdf_path} 和 {png_path}")

if __name__ == "__main__":
    train_and_plot(episodes=1000)

