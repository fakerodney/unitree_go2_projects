# Unitree Go2 强化学习训练教程

> 本文档面向有一定技术背景、但尚未深入接触机器人强化学习的读者。

---

## 1. 我们在做什么？

我们在用 **强化学习（Reinforcement Learning, RL）** 教一只虚拟的四足机器狗（Unitree Go2）学会走路。

整个流程可以用一句话概括：

> **在 GPU 物理模拟器中同时运行几千只虚拟机器狗，让它们通过"试错"自己学会走路，然后把学到的"大脑"（神经网络）导出，装到真实机器狗上。**

```mermaid
graph LR
    A[定义任务和奖励] --> B[GPU 并行仿真训练]
    B --> C[导出神经网络模型]
    C --> D[部署到真实 Go2 机器狗]
```

---

## 2. 技术栈总览

| 技术 | 作用 | 类比 |
|:---|:---|:---|
| **Isaac Sim** | NVIDIA 的物理引擎/渲染器，模拟真实世界的重力、碰撞、摩擦 | 一个超级逼真的游戏引擎 |
| **Isaac Lab** | 基于 Isaac Sim 的 RL 训练框架，管理环境、奖励、观测 | 训练场的管理系统 |
| **RSL-RL** | 苏黎世机器人系统实验室开发的 RL 算法库，实现 PPO 算法 | 机器狗的"教练" |
| **unitree_rl_lab** | Unitree 官方的任务配置包，定义 Go2 的关节、奖励函数等 | 定制化的课程大纲 |
| **PyTorch** | 底层神经网络框架 | 机器狗"大脑"的载体 |
| **unitree_sdk2** | Unitree 的硬件 SDK，用于在真实机器狗上运行模型 | 真实世界的遥控器 |
| **ROS2** | 机器人操作系统，用于传感器数据通信（本项目中非必须） | 机器人各部件之间的通信总线 |

> [!NOTE]
> 本项目中 **ROS2 不是必须的**。训练和推理完全在 Isaac Lab 框架内完成。ROS2 主要用于真实机器狗上的传感器集成和更复杂的自主导航场景。

---

## 3. 核心概念：强化学习如何训练机器狗

### 3.1 不是"狗向狗学习"，而是"共享同一个大脑"

你看到的 16 只狗**不是互相学习**的关系。真正的机制是：

```
┌─────────────────────────────────────────────┐
│          一个共享的神经网络（Actor）            │
│   输入: 45维观测 → 输出: 12维关节角度指令        │
└──────────────┬──────────────────────────────┘
               │ 同一个网络，同时控制所有狗
    ┌──────────┼──────────┐
    ▼          ▼          ▼
  狗 #0      狗 #1  ...  狗 #4095
  (环境0)    (环境1)     (环境4095)
    │          │          │
    ▼          ▼          ▼
  各自独立地产生经验（观测、动作、奖励）
    │          │          │
    └──────────┼──────────┘
               ▼
     汇总所有经验，更新神经网络参数
```

- 所有狗共享**同一个神经网络**，但每只狗处于**不同的随机环境**（不同的地形、不同的初始姿态、不同的速度指令）
- 每只狗独立产生"经验"（我做了什么动作 → 得到了什么奖励）
- 所有经验**汇总在一起**用来更新这一个共享网络
- **没有"狗1比狗2优秀"的比较**，而是统计意义上的平均：所有狗的经验加在一起，告诉网络"什么动作在什么情况下更好"

> [!IMPORTANT]
> 多只狗的意义是**加速数据收集**，不是竞争。4096 只狗同时跑，等于 1 只狗跑 4096 倍的时间。这就是为什么 GPU 并行仿真如此重要。

### 3.2 PPO 算法简介

我们使用的算法叫 **PPO（Proximal Policy Optimization）**，它的训练循环是：

```
重复 3000 次 {
    1. 用当前网络控制所有狗走 24 步（收集经验）
    2. 计算每步的奖励
    3. 用这些经验更新网络参数（梯度下降）
    4. 保存 checkpoint
}
```

- **策略网络（Actor）**：输入观测，输出动作。就是机器狗的"大脑"。
- **价值网络（Critic）**：评估当前状态有多好。辅助训练用，部署时不需要。

### 3.3 观测（输入）和动作（输出）

**神经网络输入（45 维观测向量）**：

| 观测量 | 维度 | 含义 |
|:---|:---:|:---|
| `base_ang_vel` | 3 | 机体角速度（陀螺仪） |
| `projected_gravity` | 3 | 重力在机体坐标系的投影（判断倾斜） |
| `velocity_commands` | 3 | 期望速度指令（前进、横移、转弯） |
| `joint_pos_rel` | 12 | 12 个关节的相对角度 |
| `joint_vel_rel` | 12 | 12 个关节的角速度 |
| `last_action` | 12 | 上一步的动作 |

**神经网络输出（12 维动作向量）**：

Go2 有 4 条腿 × 3 个关节（髋关节 hip、大腿 thigh、小腿 calf）= 12 个关节目标角度。

### 3.4 奖励函数：教狗"什么是好的"

奖励函数定义在 [velocity_env_cfg.py](file:///home/rodney/Documents/unitree_projects/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py#L268-L343) 的 `RewardsCfg` 类中。

| 奖励项 | 权重 | 含义 |
|:---|:---:|:---|
| `track_lin_vel_xy` | +1.5 | 跟踪目标线速度（**核心正奖励**） |
| `track_ang_vel_z` | +0.75 | 跟踪目标转弯速度 |
| `flat_orientation_l2` | -2.5 | 惩罚身体倾斜（鼓励站稳） |
| `joint_torques` | -0.0002 | 惩罚关节力矩过大（节能） |
| `action_rate` | -0.1 | 惩罚动作剧烈变化（平滑步态） |
| `feet_air_time` | +0.1 | 奖励脚离地时间（鼓励抬腿） |
| `undesired_contacts` | -1 | 惩罚非脚部触地（别用膝盖走路） |

**训练的本质**：神经网络通过反复试错，找到一组关节角度序列，使得总奖励最大化。

---

## 4. 代码结构索引

### 4.1 项目目录

```
unitree_rl_lab/
├── scripts/rsl_rl/
│   ├── train.py          ← 训练入口脚本
│   ├── play.py           ← 推理/回放入口脚本
│   └── cli_args.py       ← 命令行参数解析
│
├── source/unitree_rl_lab/unitree_rl_lab/
│   ├── tasks/locomotion/
│   │   ├── robots/go2/
│   │   │   └── velocity_env_cfg.py  ← ⭐ Go2 的环境配置（奖励、观测、地形等）
│   │   ├── agents/
│   │   │   └── rsl_rl_ppo_cfg.py    ← ⭐ PPO 算法超参数
│   │   └── mdp/                     ← 奖励/观测/终止条件的具体实现
│   └── assets/robots/unitree/       ← Go2 的 URDF/USD 模型定义
│
└── logs/rsl_rl/unitree_go2_velocity/
    └── 2026-08-08_17-56-57/         ← 训练结果目录
        ├── model_2999.pt            ← 最终模型 checkpoint
        ├── exported/
        │   ├── policy.pt            ← JIT 导出模型（部署用）
        │   └── policy.onnx          ← ONNX 导出模型（部署用）
        └── params/
            ├── env.yaml             ← 环境配置快照
            ├── agent.yaml           ← 算法配置快照
            └── deploy.yaml          ← 部署配置（关节映射等）
```

### 4.2 关键文件详解

#### 环境配置：[velocity_env_cfg.py](file:///home/rodney/Documents/unitree_projects/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py)

- [RobotSceneCfg](file:///home/rodney/Documents/unitree_projects/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py#L68-L112)：场景配置（地形、机器人模型、传感器）
- [RewardsCfg](file:///home/rodney/Documents/unitree_projects/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py#L268-L343)：奖励函数定义
- [ObservationsCfg](file:///home/rodney/Documents/unitree_projects/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py#L214-L265)：观测量定义
- [RobotPlayEnvCfg](file:///home/rodney/Documents/unitree_projects/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py#L408-L420)：推理/回放时的配置

#### 算法配置：[rsl_rl_ppo_cfg.py](file:///home/rodney/Documents/unitree_projects/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_ppo_cfg.py)

- 网络结构：`[512, 256, 128]` 三层 MLP
- 学习率：`1e-3`
- 训练步数：每次收集 24 步经验

#### 训练脚本：[train.py](file:///home/rodney/Documents/unitree_projects/unitree_rl_lab/scripts/rsl_rl/train.py)

#### 推理脚本：[play.py](file:///home/rodney/Documents/unitree_projects/unitree_rl_lab/scripts/rsl_rl/play.py)

---

## 5. 训练结果的存储格式

训练完成后，结果保存在 `logs/rsl_rl/unitree_go2_velocity/<时间戳>/` 目录下：

### 5.1 模型 Checkpoint（`.pt` 文件）

```
model_2999.pt  ← 第 2999 次迭代时的完整快照
```

包含：
- **Actor 网络权重**（策略网络 — 用于部署）
- **Critic 网络权重**（价值网络 — 仅训练时用）
- **优化器状态**（用于继续训练）
- **观测归一化参数**

### 5.2 导出的部署模型

```
exported/
├── policy.pt     ← PyTorch JIT 格式（用于 Python 部署）
└── policy.onnx   ← ONNX 格式（用于 C++/嵌入式部署）
```

这些文件只包含 Actor 网络的前向推理部分，体积小（~750KB），可以直接加载到真实机器狗上。

### 5.3 配置快照

```
params/
├── deploy.yaml   ← 部署关键参数（关节映射、观测缩放等）
├── env.yaml      ← 完整环境配置
└── agent.yaml    ← 算法超参数
```

---

## 6. 如何部署到真实的 Go2 机器狗

### 6.1 部署流程概览

```mermaid
graph TD
    A[训练完成] --> B[导出 policy.pt / policy.onnx]
    B --> C[拷贝到 Go2 机载电脑]
    C --> D[运行部署脚本]
    D --> E[读取 IMU + 关节编码器]
    E --> F[构建 45 维观测向量]
    F --> G[喂入神经网络]
    G --> H[输出 12 维关节角度]
    H --> I[发送到电机控制器]
    I --> E
```

### 6.2 具体步骤

**步骤 1：准备文件**

将以下文件拷贝到 Go2 机载电脑（通过 SSH/U盘）：
```
exported/policy.pt        ← 神经网络模型
params/deploy.yaml        ← 部署参数（关节映射、缩放系数）
```

**步骤 2：安装 unitree_sdk2_python**

Go2 机载电脑上需要安装 Unitree 的 Python SDK：
```bash
pip install unitree_sdk2_python
```

**步骤 3：编写部署脚本**

部署脚本的核心逻辑（伪代码）：

```python
import torch
from unitree_sdk2_python import Go2

# 加载训练好的策略网络
policy = torch.jit.load("policy.pt")

# 连接真实机器狗
robot = Go2()

while True:
    # 1. 从 IMU 和关节编码器读取传感器数据
    imu_data = robot.get_imu()          # 角速度、重力方向
    joint_pos = robot.get_joint_pos()   # 12 个关节角度
    joint_vel = robot.get_joint_vel()   # 12 个关节速度

    # 2. 构建观测向量（与训练时一致）
    obs = build_observation(imu_data, joint_pos, joint_vel, command, last_action)

    # 3. 神经网络推理
    action = policy(obs)

    # 4. 发送关节角度指令到电机
    target_pos = default_pos + action * scale  # deploy.yaml 中的 scale 和 offset
    robot.set_joint_pos(target_pos)

    # 5. 等待一个控制周期（20ms = 50Hz）
    time.sleep(0.02)
```

> [!WARNING]
> **Sim-to-Real 部署有风险！** 建议首次部署时：
> 1. 先用吊绳悬挂机器狗，让腿悬空运行
> 2. 确认关节运动正常后再放到地面
> 3. 准备好随时按下急停按钮

### 6.3 deploy.yaml 关键字段说明

```yaml
joint_ids_map: [3, 0, 9, 6, ...]   # 仿真关节顺序 → 真实电机顺序的映射
step_dt: 0.02                       # 控制频率 = 50Hz
default_joint_pos: [0.1, -0.1, ...] # 站立时的默认关节角度
scale: [0.25, 0.25, ...]            # 动作缩放系数
offset: [0.1, -0.1, ...]            # 动作偏移（= 默认站姿）
```

---

## 7. 常用命令速查

### 训练（无界面，速度最快）
```bash
cd ~/Documents/unitree_projects/unitree_rl_lab
source ~/Documents/unitree_projects/IsaacLab/env_isaaclab/bin/activate
export LD_LIBRARY_PATH=$(python3 -c "import site, glob, os; print(':'.join(glob.glob(os.path.join(site.getsitepackages()[0], 'nvidia/*/lib'))))"):$LD_LIBRARY_PATH

python scripts/rsl_rl/train.py --task Unitree-Go2-Velocity --num_envs 4096 --max_iterations 3000 --headless
```

### 训练（带 3D 界面观看）
```bash
python scripts/rsl_rl/train.py --task Unitree-Go2-Velocity --num_envs 16 --max_iterations 3000 --viz kit
```

### 回放训练结果（带 3D 界面）
```bash
python scripts/rsl_rl/play.py --task Unitree-Go2-Velocity --num_envs 16 --viz kit
```

### 关键参数说明
| 参数 | 含义 |
|:---|:---|
| `--num_envs N` | 同时仿真的机器狗数量 |
| `--max_iterations N` | 训练迭代次数 |
| `--viz kit` | 打开 3D GUI 窗口 |
| `--headless` | 无界面模式（训练更快） |

---

## 8. 常见问题

**Q: 为什么刚开始训练时狗都在摔倒？**
A: 正常！神经网络权重是随机初始化的，此时输出的关节角度也是随机的。通过不断试错和奖励反馈，网络会逐渐学会保持平衡和走路。

**Q: 训练多久狗能学会走路？**
A: 使用 4096 个并行环境 + 无界面模式，大约 500~1000 个 iteration（约 5~10 分钟）就能看到初步的行走能力。3000 个 iteration 后步态较为成熟。

**Q: 仿真中学到的策略，放到真实机器狗上能直接用吗？**
A: 基本可以，但需要注意 Sim-to-Real Gap（仿真与现实的差距）。训练中已经加入了一些域随机化（Domain Randomization）来缩小这个差距，比如随机化地面摩擦力、机体质量等。参见 [EventCfg](file:///home/rodney/Documents/unitree_projects/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py#L115-L184)。
