# Parameter Extraction for SAGIN Coalition-MAPPO Paper

## Task 1: Problem Formulation (Optimization Objective and Constraints)

Based on the actual code implementation in `main.py` and `train_and_plot.py`.

### 1. Global Optimization Objective
The system is maximizing the **System Utility** $v(\mathcal{S})$, which is represented in the codebase (inside the `_calculate_utility` function) as a combination of three competing metrics: Cooperative Throughput, Total Energy Cost, and Queuing Delay. 

The global optimization objective is formally defined as calculating the Shapley-based marginal contribution driven by the underlying utility:

$$ \max \sum_{i \in \mathcal{N}} r_i(t) $$

Where the pure physical utility for a coalition $\mathcal{S}$ is mapped inside the environment as:
$$ v(\mathcal{S}) = \frac{\text{Throughput}(\mathcal{S})}{10^6} - \omega_1 \frac{\text{TotalEnergyCost}(\mathcal{S})}{1000} - \omega_2 \text{DelayCost}(\mathcal{S}) $$

**Throughput Formulation (Shannon Capacity Proxy):**
$$ \text{Throughput} = \sum_{k=1}^K B \cdot \log_2 \left( 1 + \frac{\sum_{i \in \mathcal{S}} \left( p_i P_{\max} \frac{10^{-4}}{d_{i,k}^2} \right)}{\sigma^2} \right) $$

**Reward Shaping (Penalties):**
The final instantaneous reward $r_i(t)$ obtained by each UAV $i$ also embeds strict shaping penalties:
$$ r_i(t) = \Delta_i - \kappa \mathbb{I}(a^c_i(t) \neq a^c_i(t-1)) - \psi \mathbb{I}(E^{\text{res}}_i \le 0) $$
where $\Delta_i$ is the exact Marginal Contribution $v(\mathcal{S}) - v(\mathcal{S} \setminus \{i\})$ substituting the computation-heavy factorial Shapley.

---

### 2. Constraints Configured in the Environment
#### A. Power Allocation Constraint (Continuous Action Head)
- **Code Action Space**: `spaces.Box(low=0.0, high=1.0, shape=(1,))`
- **Output of Beta Distribution**: Real-value scalar strictly bounded between $a^p_i(t) \in [0, 1]$.
- **Physical Mapping**: This ratio is scaled inside the environment by $P_{\max} = 2.0$ Watts. Allowing the actual transmit power $P_{tx,i}$ to be precisely contained within:
  $$ 0 \le P_{tx,i}(t) \le 2.0 \text{ W} $$
  *(Note: Assuming an amplifier efficiency $\eta=0.8$, the actual consumed transmission power is $p \cdot P_{\max} / 0.8$)*.

#### B. Coalition Assignment Constraint (Discrete Action Head)
- **Code Action Space**: `spaces.Discrete(self.M)`
- **Discrete Output Rule**: By applying the Softmax over `self.coalition_head` logits to Categorical distribution, it unconditionally extracts a single mutually exclusive index $a^c_i(t) \in \{0, 1, \dots, M-1\}$.
- **Physical Constraint Mapping**:
  A single UAV **MUST** join exactly **one** coalition at any timestep $t$. It cannot participate in multiple coalitions concurrently nor can it abstain from the coalition indices entirely. 
  *(It acts purely independently if and only if it places itself in a coalition populated by no one else).*

---

## Task 2: Simulation Parameters (Hardcoded Values from Source)

The following parameters have been meticulously extracted from the constructor of `SAGIN_Coalition_Env` and the implementation details of the MAPPO runner.

| Category | Parameter Name | Math Notation | Value / Bound | Notes from Code |
| :--- | :--- | :---: | :--- | :--- |
| **Network Topology** | Number of UAVs | $N$ | 10, 15, 20 | Used for expansion evaluation. Base env `num_uavs` default is 8 or 6. |
| | Number of Earth Users (UEs) | $K$ | 20 | Fixed at 20 across evaluation and trainers. |
| | Virtual Coalitions limit | $M$ | 3 or 4 | 4 in evaluation; 3 in main testbed. |
| **Physical Environment** | Area Size (Square map) | $L \times W$ | 2000.0 m | 2D bounding box boundaries. |
| | UAV Min/Max Altitude | $h_{\text{uav}}$ | [100.0, 300.0] m | Bounds for Z height. |
| | LEO Satellite Altitude | $h_{\text{leo}}$ | 500,000.0 m | Z-position constant for the LEO object. |
| | UAV Max Velocity | $v_{\max}$| 25.0 m/s | Implemented with 3D reflection rebounds. |
| | LEO Orbital Velocity (Linear proxy) | $v_{\text{leo}}$| 7500.0 m/s | |
| | Carrier Bandwidth | $B$ | 1 MHz | Abstracted as `self.B = 1e6` |
| | Max Transmit Power limit| $P_{\max}$ | 2.0 W | |
| | Gaussian Noise | $\sigma^2$ | $1 \times 10^{-11}$ W | |
| | Energy Storage Capacity of UAV | $E_{\max}$ | 500,000.0 J | |
| **MAPPO & Network Params**| Actor / Critic Architecture | - | Shared MLP | 2 hidden layers (sizes 128->128 or 256->128) |
| | Actor Learning Rate | $lr_{\text{actor}}$ | $1 \times 10^{-4}$ | Using Adam Optimizer |
| | Critic Learning Rate | $lr_{\text{critic}}$ | $3 \times 10^{-4}$ | Using Adam Optimizer |
| | Discount Factor | $\gamma$ | 0.99 | |
| | GAE Lambda | $\lambda$ | 0.95 | |
| | PPO Clpping Ratio | $\epsilon$ | 0.2 | `clip_ratio = 0.2` |
| | Entropy Coefficient | $c_{\text{ent}}$ | 0.01 | Promotes exploration. |
| **Reward Shaping Params** | Switching Penalty | $\kappa$ | 10.0 | |
| | Failure / Outage Penalty | $\psi$ | 50.0 | Activated if $E_{\text{res}} \le 0$ |
| | Trade-off Weights | $\omega_1, \omega_2$ | 1.0, 1.0 | Equally weights energy cost and delay. |
| **Training Execution** | Timestep step size | $\Delta t$ | 0.1 s | E.g. `self.uav_pos += self.uav_vel * 0.1` |
| | Max Steps per Episode | $t_{\max}$ | 100 | Time horizon per trajectory |
| | Training Epochs/Episodes| | 1000 | |
| | Evaluation Seeds | `seed` | 42 to 46 | $42+ep$ loops. |

> **Disclaimer Regarding Physics Modularity:** 
> Please be aware of the following aggressive simplifications extracted directly from your mathematics to consider wording carefully in the paper:
> 1. **UAV Energy Model**: You're employing a proxy curve $p_{fly} = 100(1+...)$ and deducting $100 + p \times 2.0$ iteratively. While loosely following rotary-wing drone kinetics, it's not a rigorous closed-form aerodynamic equation.
> 2. **Rician/Path Loss proxy**: The channel gains are evaluated simply under $g = \frac{1\times 10^{-4}}{d^2}$ (Empty space path-loss). No sophisticated fast-fading Rician or Rayleigh distribution objects are actually injected inside the timestep loops beyond pure distance-squared decay.
> 3. **NOMA capacity**: Cooperative throughput accumulates linearly as a summation of powers over noise without strictly mapping Successive Interference Cancellation (SIC) decoding orders. If queried by a reviewer looking for True NOMA formulas, label this as 'Cooperative Beamforming with aggregated received powers'.
