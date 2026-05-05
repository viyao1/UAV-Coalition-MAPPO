import numpy as np
import gymnasium as gym
from gymnasium import spaces
import plotly.graph_objects as go
from scipy.spatial import ConvexHull
import math

class SAGIN_Coalition_Env(gym.Env):
    """
    空天地一体化网络 (SAGIN) 联盟博弈多智能体强化学习环境
    严格遵循 Coalition-MAPPO 算法架构设计
    """
    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(self, num_uavs=6, num_ues=15, num_coalitions=3, max_steps=100):
        super(SAGIN_Coalition_Env, self).__init__()
        
        # --- 系统参数初始化 ---
        self.N = num_uavs         # UAV 数量 (Agents)
        self.K = num_ues          # UE 数量
        self.M = num_coalitions   # 虚拟联盟的最大数量
        self.max_steps = max_steps
        self.current_step = 0
        
        self.agents = [f"uav_{i}" for i in range(self.N)]
        
        # 物理边界参数 (单位: 米)
        self.area_size = 2000.0
        self.uav_min_h, self.uav_max_h = 100.0, 300.0
        self.v_max_uav = 25.0     # UAV 最大速度 m/s
        self.leo_v = 7500.0       # LEO 卫星轨道速度 m/s (简化为直线运动)
        
        # 通信与能耗参数
        self.B = 1e6              # 带宽 1MHz
        self.P_max = 2.0          # UAV 最大发射功率 (Watts)
        self.sigma2 = 1e-11       # 噪声功率
        self.E_max = 500000.0     # UAV 初始最大能量 (Joules)
        
        # 奖励塑形权重
        self.omega1, self.omega2 = 1.0, 1.0
        self.penalty_switch = 10.0
        self.penalty_fail = 50.0

        # --- 动作空间 (Hybrid Action Space) ---
        # 离散: 选择联盟 (0 to M-1); 连续: 发射功率比例 [0, 1]
        self.action_spaces = {
            agent: spaces.Dict({
                "coalition": spaces.Discrete(self.M),
                "power": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
            }) for agent in self.agents
        }
        
        # --- 状态空间 (Observation Space) ---
        # obs = [q_i(3), v_i(3), E_res(1), h_si(1), g_ik(K), a_c_prev(1)] 
        obs_dim = 3 + 3 + 1 + 1 + self.K + 1
        self.observation_spaces = {
            agent: spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32) 
            for agent in self.agents
        }
        
        # 内部状态存储
        self.state = {}
        self.colors = ['#00F5FF', '#FF1493', '#39FF14', '#FFD700', '#B026FF'] # 联盟可视化颜色

    def reset(self, seed=None, options=None):
        np.random.seed(seed)
        self.current_step = 0
        
        # 1. 初始化 3D 坐标
        # LEO 坐标 (高度 500km，这里为了可视化等比例，Z轴做逻辑映射)
        self.leo_pos = np.array([0.0, self.area_size/2, 500000.0]) 
        
        # UE 坐标 (地面 Z=0)
        self.ue_pos = np.random.uniform(0, self.area_size, size=(self.K, 3))
        self.ue_pos[:, 2] = 0.0
        
        # UAV 状态初始化
        self.uav_pos = np.random.uniform(0, self.area_size, size=(self.N, 3))
        self.uav_pos[:, 2] = np.random.uniform(self.uav_min_h, self.uav_max_h, size=self.N)
        self.uav_vel = np.random.uniform(-self.v_max_uav, self.v_max_uav, size=(self.N, 3))
        
        self.energy = np.full(self.N, self.E_max)
        self.prev_coalition = np.random.randint(0, self.M, size=self.N)
        
        return self._get_obs(), {}

    def _get_obs(self):
        """生成符合理论模型的局部观测 o_i(t)"""
        obs_dict = {}
        # 简化的信道计算 (基于距离的路径损耗作为 Proxy)
        d_leo = np.linalg.norm(self.uav_pos - self.leo_pos, axis=1)
        h_si = 1.0 / (d_leo ** 2 + 1e-5) # 星地信道增益
        
        for i, agent in enumerate(self.agents):
            d_ue = np.linalg.norm(self.ue_pos - self.uav_pos[i], axis=1)
            g_ik = 1.0 / (d_ue ** 2 + 1e-5) # 空地信道 Rician 衰落代理
            
            obs = np.concatenate([
                self.uav_pos[i], self.uav_vel[i], 
                [self.energy[i] / self.E_max], # 归一化能量
                [h_si[i]], g_ik, 
                [self.prev_coalition[i]]
            ]).astype(np.float32)
            obs_dict[agent] = obs
            
        return obs_dict

    def _calculate_utility(self, coalition_members, power_allocs):
        """严格对应理论公式计算联盟总效用 v(S)"""
        if not coalition_members: return 0.0
        
        S_idx = [int(a.split('_')[1]) for a in coalition_members]
        throughput = 0.0
        total_energy_cost = 0.0
        
        # 计算协作吞吐量 (近似 NOMA 叠加)
        for k in range(self.K):
            received_power = 0.0
            for idx, p in zip(S_idx, power_allocs):
                d = np.linalg.norm(self.uav_pos[idx] - self.ue_pos[k])
                g = 1e-4 / (d**2) # 信道增益
                received_power += p * self.P_max * g
            throughput += self.B * np.log2(1 + received_power / self.sigma2)
            
        # 计算能耗与延迟成本
        for idx, p in zip(S_idx, power_allocs):
            v_norm = np.linalg.norm(self.uav_vel[idx])
            # 简化版无人机飞行功率学公式
            p_fly = 100 * (1 + 3 * v_norm**2 / 100) + 0.5 * 1.2 * 0.5 * v_norm**3 
            p_tx = p * self.P_max / 0.8 # 考虑功放效率
            total_energy_cost += (p_fly + p_tx)
            
        # 简化的排队延迟成本
        delay_cost = 1.0 / (1e7 - throughput + 1e-5) if throughput < 1e7 else 100.0
        
        # 返回 v(S)
        return throughput / 1e6 - self.omega1 * (total_energy_cost/1000) - self.omega2 * delay_cost

    def step(self, action_dict):
        rewards = {agent: 0.0 for agent in self.agents}
        info = {agent: {} for agent in self.agents}
        
        # 1. 解析动作并划分联盟
        coalitions = {m: [] for m in range(self.M)}
        power_alloc = {}
        current_c = np.zeros(self.N)
        
        for i, agent in enumerate(self.agents):
            c_idx = int(action_dict[agent]["coalition"])
            p_val = float(action_dict[agent]["power"][0])
            coalitions[c_idx].append(agent)
            power_alloc[agent] = p_val
            current_c[i] = c_idx

        # 2. 计算奖励 (基于边际贡献的 Shapley 近似)
        for c_idx, members in coalitions.items():
            if not members: continue
            p_allocs = [power_alloc[m] for m in members]
            v_S = self._calculate_utility(members, p_allocs)
            
            for i, agent in enumerate(members):
                # O(1) 复杂度的边际贡献近似 (直接从 v(S) 中剔除该智能体的单边贡献)
                # 算法总时间复杂度降至 O(N)，完全避免了精确计算 Shapley 值 O(2^N) 的灾难
                members_without_i = members[:i] + members[i+1:]
                p_without_i = p_allocs[:i] + p_allocs[i+1:]
                v_S_minus_i = self._calculate_utility(members_without_i, p_without_i)
                
                marginal_contribution = v_S - v_S_minus_i
                uav_idx = int(agent.split('_')[1])
                
                # Reward Shaping: 惩罚项
                switch_pen = self.penalty_switch if current_c[uav_idx] != self.prev_coalition[uav_idx] else 0.0
                fail_pen = self.penalty_fail if self.energy[uav_idx] <= 0 else 0.0
                
                # 最终即时奖励 r_i(t)
                rewards[agent] = marginal_contribution - switch_pen - fail_pen
                
                # 扣除能量
                self.energy[uav_idx] -= (100 + power_alloc[agent] * self.P_max)
                
                # 计算并记录当前智能体的近似 SINR (用于画图)
                max_sinr_db = -50.0
                for k in range(self.K):
                    d = np.linalg.norm(self.uav_pos[uav_idx] - self.ue_pos[k])
                    g = 1e-4 / (d**2)
                    rx_pwr = power_alloc[agent] * self.P_max * g
                    
                    interference = 0.0
                    for other_c, other_members in coalitions.items():
                        if other_c != c_idx:
                            for om in other_members:
                                o_idx = int(om.split('_')[1])
                                o_d = np.linalg.norm(self.uav_pos[o_idx] - self.ue_pos[k])
                                o_g = 1e-4 / (o_d**2)
                                interference += power_alloc[om] * self.P_max * o_g
                                
                    sinr_linear = rx_pwr / (self.sigma2 + interference)
                    sinr_db = 10 * np.log10(sinr_linear + 1e-10)
                    if sinr_db > max_sinr_db:
                        max_sinr_db = sinr_db
                        
                info[agent]['sinr_db'] = max_sinr_db

        # 3. 物理环境状态演化 (3D 动态系统)
        self.prev_coalition = current_c.copy()
        
        # LEO 轨道移动
        self.leo_pos[0] += self.leo_v * 0.1 # 0.1s timeslot
        
        # UAV Random Waypoint 移动 (含反弹逻辑)
        self.uav_pos += self.uav_vel * 0.1
        for i in range(self.N):
            # 边界反弹
            for dim in range(2):
                if self.uav_pos[i, dim] < 0 or self.uav_pos[i, dim] > self.area_size:
                    self.uav_vel[i, dim] *= -1
            if self.uav_pos[i, 2] < self.uav_min_h or self.uav_pos[i, 2] > self.uav_max_h:
                self.uav_vel[i, 2] *= -1

        self.current_step += 1
        terminated = {agent: False for agent in self.agents}
        truncated = {agent: self.current_step >= self.max_steps for agent in self.agents}
        
        # 存储当前动作供渲染使用
        self.last_actions = action_dict
        
        for agent in self.agents:
            info[agent]['throughput'] = max(0, rewards[agent])
        
        return self._get_obs(), rewards, terminated, truncated, info

    def render(self):
        """基于 Plotly 的高科技感 3D 拓扑与凸包可视化"""
        fig = go.Figure()

        # 1. 绘制地面用户 UE (灰色点)
        fig.add_trace(go.Scatter3d(
            x=self.ue_pos[:,0], y=self.ue_pos[:,1], z=self.ue_pos[:,2],
            mode='markers', marker=dict(size=4, color='lightgrey', symbol='circle'),
            name='Ground UEs'
        ))

        # 2. 绘制 LEO 卫星 (高空)
        # 视觉压缩 Z 轴以便于在一个图中展示，原高度 500km，画图高度压到 1000m
        vis_leo_z = 1000.0 
        fig.add_trace(go.Scatter3d(
            x=[self.leo_pos[0]], y=[self.leo_pos[1]], z=[vis_leo_z],
            mode='markers', marker=dict(size=12, color='white', symbol='diamond'),
            name='LEO Satellite'
        ))

        # 3. 绘制 UAV 与 联盟 3D 凸包 (Convex Hull)
        if hasattr(self, 'prev_coalition'):
            for c_idx in range(self.M):
                members_idx = np.where(self.prev_coalition == c_idx)[0]
                if len(members_idx) == 0: continue
                
                color = self.colors[c_idx % len(self.colors)]
                pts = self.uav_pos[members_idx]
                
                # 绘制该联盟的 UAV
                fig.add_trace(go.Scatter3d(
                    x=pts[:,0], y=pts[:,1], z=pts[:,2],
                    mode='markers+text',
                    marker=dict(size=8, color=color, symbol='cross'), # 修改为十字形散点
                    text=[f"UAV-{i}" for i in members_idx],
                    textposition="top center",
                    name=f'Coalition {c_idx}'
                ))

                # 绘制 3D 凸包包裹 (需至少 3 个点，直接使⽤ Mesh3d 设置 alphahull=0 即可)
                if len(pts) >= 3:
                    fig.add_trace(go.Mesh3d(
                        x=pts[:,0], y=pts[:,1], z=pts[:,2],
                        alphahull=0,  # 确保是标准凸包几何体
                        color=color, 
                        opacity=0.2,  # 半透明科技感
                        name=f'Hull {c_idx}'
                    ))
                elif len(pts) == 2:
                    # 只有两个点时连线表示
                    fig.add_trace(go.Scatter3d(
                        x=pts[:,0], y=pts[:,1], z=pts[:,2],
                        mode='lines', line=dict(color=color, width=2, dash='dot'),
                        showlegend=False
                    ))

        # 4. 活跃的星地/空地链路可视化 (半透明射线)
        # 从 LEO 到每个联盟的一个代表无人机 (Cluster Head) 连线
        for c_idx in range(self.M):
            members_idx = np.where(self.prev_coalition == c_idx)[0]
            if len(members_idx) > 0:
                head_uav = self.uav_pos[members_idx[0]]
                fig.add_trace(go.Scatter3d(
                    x=[self.leo_pos[0], head_uav[0]], 
                    y=[self.leo_pos[1], head_uav[1]], 
                    z=[vis_leo_z, head_uav[2]],
                    mode='lines', line=dict(color='white', width=1, dash='dash'),
                    opacity=0.4, showlegend=False
                ))

        # 布局设置：暗黑科技风 (Dark Mode)
        fig.update_layout(
            title="SAGIN MADRL Coalition Dynamic Topology",
            template="plotly_dark",
            scene=dict(
                xaxis=dict(showgrid=False, zeroline=False, visible=False),
                yaxis=dict(showgrid=False, zeroline=False, visible=False),
                zaxis=dict(showgrid=False, zeroline=False, visible=False),
                camera=dict(eye=dict(x=1.2, y=1.2, z=0.6))
            ),
            margin=dict(l=0, r=0, t=40, b=0)
        )

        fig.show()

    def close(self):
        pass