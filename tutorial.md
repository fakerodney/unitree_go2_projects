# Training Unitree Go2 with Reinforcement Learning

> This guide is intended for readers with a technical background who are new to reinforcement learning for robotics.

---

## 1. What Are We Building?

We use **reinforcement learning (RL)** to teach a simulated Unitree Go2 quadruped robot how to walk.

The entire process can be summarized in one sentence:

> **Run thousands of simulated robots in parallel in a GPU physics simulator, let them learn to walk through trial and error, then export the learned neural network—the robot's "brain"—and deploy it to a real Go2.**

```mermaid
graph LR
    A[Define the task and rewards] --> B[Train in GPU-parallel simulation]
    B --> C[Export the neural network]
    C --> D[Deploy to a real Go2]
```

---

## 2. Technology Stack

| Technology | Role | Analogy |
|:---|:---|:---|
| **Isaac Sim** | NVIDIA's physics and rendering engine, which simulates gravity, collisions, and friction | A highly realistic game engine |
| **Isaac Lab** | An RL framework built on Isaac Sim that manages environments, observations, rewards, and other task components | The training facility's management system |
| **RSL-RL** | An RL library developed by the Robotics Systems Lab at ETH Zurich; it provides the PPO implementation used here | The robot's coach |
| **unitree_rl_lab** | Unitree's task configuration package, which defines the Go2 model, rewards, observations, and related settings | A customized curriculum |
| **PyTorch** | The underlying neural-network framework | The platform that hosts the robot's "brain" |
| **unitree_sdk2** | Unitree's hardware SDK for communicating with and controlling the physical robot | The real-world control interface |
| **ROS 2** | A robotics middleware commonly used for sensor communication and larger autonomy systems; it is not required by this project | A communication bus between robot components |

> [!NOTE]
> **ROS 2 is not required for this project.** Training and policy inference run entirely within Isaac Lab. ROS 2 is mainly relevant when integrating additional sensors or building more complex autonomous-navigation systems on the physical robot.

---

## 3. How Reinforcement Learning Trains the Robot

### 3.1 The Robots Share One Brain

The 16 robots shown during playback are **not learning from one another**. They are all controlled by the same neural network:

```
┌──────────────────────────────────────────────┐
│          One shared neural network           │
│   Input: 45 observations → Output: 12 actions│
└────────────────┬─────────────────────────────┘
                 │ The same network controls every robot
      ┌──────────┼──────────┐
      ▼          ▼          ▼
   Robot #0   Robot #1  ... Robot #4095
   (env 0)    (env 1)       (env 4095)
      │          │          │
      ▼          ▼          ▼
   Each environment independently produces
   experience: observations, actions, and rewards
      │          │          │
      └──────────┼──────────┘
                 ▼
       Aggregate all experience and
       update the shared network
```

- Every robot uses **the same neural network**, but each one runs in an independent randomized environment with different terrain, initial poses, and velocity commands.
- Each robot independently produces experience: what action it took and what reward it received.
- Experience from all environments is combined to update the one shared network.
- There is no direct comparison in which one robot "beats" another. Instead, the combined experience statistically tells the network which actions work well in which situations.

> [!IMPORTANT]
> The purpose of running many robots is to **collect data faster**, not to make them compete. Running 4,096 robots in parallel collects experience at roughly the rate of one robot running for 4,096 times as long. This is why GPU-parallel simulation is so valuable.

### 3.2 PPO in Brief

This project uses **Proximal Policy Optimization (PPO)**. A simplified training loop looks like this:

```
Repeat for 3,000 iterations {
    1. Use the current policy to control every robot for 24 steps
    2. Calculate the reward for every step
    3. Update the neural-network parameters with the collected experience
    4. Save checkpoints at the configured interval
}
```

- **Actor (policy network):** Takes observations as input and produces actions. This becomes the deployed robot "brain."
- **Critic (value network):** Estimates how valuable the current state is. It supports training but is not needed during deployment.

### 3.3 Observations and Actions

**Policy input: a 45-dimensional observation vector**

| Observation | Dimensions | Meaning |
|:---|:---:|:---|
| `base_ang_vel` | 3 | Base angular velocity measured by the IMU gyroscope |
| `projected_gravity` | 3 | Gravity projected into the robot's body frame, indicating its orientation |
| `velocity_commands` | 3 | Desired forward, lateral, and yaw velocities |
| `joint_pos_rel` | 12 | Relative positions of the 12 joints |
| `joint_vel_rel` | 12 | Velocities of the 12 joints |
| `last_action` | 12 | The action produced on the previous control step |

**Policy output: a 12-dimensional action vector**

The Go2 has four legs with three actuated joints per leg—hip, thigh, and calf—for a total of 12 target joint positions.

### 3.4 Rewards: Defining Good Behavior

The reward configuration is defined by `RewardsCfg` in [velocity_env_cfg.py](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py#L268-L343).

| Reward term | Weight | Purpose |
|:---|:---:|:---|
| `track_lin_vel_xy` | +1.5 | Tracks the commanded planar velocity—the **primary positive reward** |
| `track_ang_vel_z` | +0.75 | Tracks the commanded yaw velocity |
| `flat_orientation_l2` | -2.5 | Penalizes body tilt and encourages stability |
| `joint_torques` | -0.0002 | Penalizes excessive joint torque and encourages efficiency |
| `action_rate` | -0.1 | Penalizes rapid action changes and encourages smooth motion |
| `feet_air_time` | +0.1 | Rewards appropriate foot air time and encourages stepping |
| `undesired_contacts` | -1 | Penalizes non-foot contacts, such as walking on the knees |

In essence, training searches for joint-motion sequences that maximize the total reward over time.

---

## 4. Codebase Map

### 4.1 Project Structure

```
unitree_rl_lab/
├── scripts/rsl_rl/
│   ├── train.py          ← Training entry point
│   ├── play.py           ← Inference and playback entry point
│   └── cli_args.py       ← Command-line arguments
│
├── source/unitree_rl_lab/unitree_rl_lab/
│   ├── tasks/locomotion/
│   │   ├── robots/go2/
│   │   │   └── velocity_env_cfg.py  ← Go2 environment, rewards, observations, and terrain
│   │   ├── agents/
│   │   │   └── rsl_rl_ppo_cfg.py    ← PPO hyperparameters
│   │   └── mdp/                     ← Reward, observation, command, and curriculum implementations
│   └── assets/robots/                ← Unitree robot URDF/USD configuration
│
└── logs/rsl_rl/unitree_go2_velocity/
    └── <timestamp>/                  ← One training run
        ├── model_2999.pt             ← Example training checkpoint
        ├── exported/
        │   ├── policy.pt             ← Exported JIT policy
        │   └── policy.onnx           ← Exported ONNX policy
        └── params/
            ├── env.yaml              ← Environment configuration snapshot
            ├── agent.yaml            ← Agent configuration snapshot
            └── deploy.yaml           ← Deployment and joint-mapping configuration
```

The `logs` directory is generated locally during training and is ignored by Git.

### 4.2 Important Files

#### Environment configuration

[velocity_env_cfg.py](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py) contains:

- [`RobotSceneCfg`](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py#L68-L112): Terrain, robot assets, sensors, and lighting.
- [`ObservationsCfg`](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py#L214-L265): Actor and critic observations.
- [`RewardsCfg`](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py#L268-L343): Reward terms and weights.
- [`RobotPlayEnvCfg`](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py#L408-L419): Overrides used for policy playback.

#### PPO configuration

[rsl_rl_ppo_cfg.py](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_ppo_cfg.py) defines:

- Actor and critic MLPs with hidden layers `[512, 256, 128]`.
- An initial learning rate of `1e-3`.
- Rollouts of 24 steps per environment before each update.

#### Entry points

- [train.py](scripts/rsl_rl/train.py): Creates the environment, starts RSL-RL training, and saves checkpoints and configuration snapshots.
- [play.py](scripts/rsl_rl/play.py): Loads a checkpoint, runs inference, and exports JIT and ONNX policies.

---

## 5. Training Outputs

Training results are written to:

```
logs/rsl_rl/unitree_go2_velocity/<timestamp>/
```

### 5.1 Training Checkpoints

```
model_2999.pt  ← Full training state at iteration 2,999
```

A checkpoint typically contains:

- Actor network weights used by the deployed policy.
- Critic network weights used only during training.
- Optimizer state for resuming training.
- Observation-normalization state when normalization is enabled.

### 5.2 Exported Deployment Models

```
exported/
├── policy.pt     ← PyTorch JIT model for Python inference
└── policy.onnx   ← ONNX model for C++ or embedded inference
```

These exports contain the policy inference path needed at deployment time rather than the entire training state.

### 5.3 Configuration Snapshots

```
params/
├── deploy.yaml   ← Joint mapping, observation terms, and action-processing settings
├── env.yaml      ← Complete environment configuration
└── agent.yaml    ← PPO and runner configuration
```

Keeping the policy and `deploy.yaml` together is essential: deployment must reproduce the same observation ordering and action processing used during training.

---

## 6. Deploying to a Physical Go2

### 6.1 Deployment Pipeline

```mermaid
graph TD
    A[Complete training] --> B[Export policy.pt and policy.onnx]
    B --> C[Validate with MuJoCo sim-to-sim]
    C --> D[Load the policy and deploy.yaml]
    D --> E[Read IMU and joint state]
    E --> F[Build the 45-dimensional observation]
    F --> G[Run policy inference]
    G --> H[Produce 12 joint actions]
    H --> I[Send motor commands]
    I --> E
```

The repository's supported deployment path is the C++ controller under [`deploy/robots/go2`](deploy/robots/go2), using Unitree SDK2 and ONNX Runtime. The Python snippet below is conceptual pseudocode rather than a drop-in SDK2 program.

### 6.2 Conceptual Control Loop

```python
import time
import torch

# Load the exported policy.
policy = torch.jit.load("policy.pt")

while True:
    # 1. Read the IMU and joint encoders.
    imu_data = read_imu()
    joint_pos = read_joint_positions()
    joint_vel = read_joint_velocities()

    # 2. Reproduce the observation vector used during training.
    obs = build_observation(imu_data, joint_pos, joint_vel, command, last_action)

    # 3. Run neural-network inference.
    action = policy(obs)

    # 4. Apply the same scaling and offset recorded in deploy.yaml.
    target_pos = default_pos + action * scale
    send_joint_targets(target_pos)

    # 5. Maintain the 20 ms control period: 50 Hz.
    time.sleep(0.02)
```

> [!WARNING]
> **Sim-to-real deployment can damage the robot or injure people.** Before the first physical test:
>
> 1. Validate the policy in Isaac Lab and MuJoCo sim-to-sim.
> 2. Suspend the robot securely so its feet cannot strike the ground or nearby people.
> 3. Verify joint ordering, signs, limits, gains, and the emergency-stop path.
> 4. Keep a trained operator ready to trigger the physical emergency stop.

### 6.3 Important `deploy.yaml` Fields

The exact generated structure can change with the environment configuration, but important values include:

```yaml
joint_ids_map: [3, 0, 9, 6, ...]    # Simulation joint order → SDK motor order
step_dt: 0.02                        # Control period: 20 ms, or 50 Hz
default_joint_pos: [0.1, -0.1, ...] # Default simulated joint positions
scale: [0.25, 0.25, ...]            # Action scaling
offset: [0.1, -0.1, ...]            # Action offset, normally the default pose
```

---

## 7. Command Reference

Run these commands from the repository root after activating an environment that contains compatible versions of Isaac Sim, Isaac Lab, and RSL-RL.

### List Registered Unitree Tasks

```bash
./unitree_rl_lab.sh --list
```

### Headless Training

```bash
python scripts/rsl_rl/train.py \
    --task Unitree-Go2-Velocity \
    --num_envs 4096 \
    --max_iterations 3000 \
    --headless
```

The wrapper provides the equivalent training entry point and enables headless mode automatically:

```bash
./unitree_rl_lab.sh --train \
    --task Unitree-Go2-Velocity \
    --num_envs 4096 \
    --max_iterations 3000
```

### Playback with the GUI

```bash
python scripts/rsl_rl/play.py \
    --task Unitree-Go2-Velocity \
    --num_envs 16
```

To select a specific checkpoint, pass the supported `--checkpoint` argument to `play.py`.

### Important Arguments

| Argument | Meaning |
|:---|:---|
| `--num_envs N` | Number of simulated robots running in parallel |
| `--max_iterations N` | Number of PPO training iterations |
| `--checkpoint PATH` | Checkpoint used for playback or resuming, depending on the entry point |
| `--headless` | Runs without the graphical interface and is normally faster for training |

---

## 8. Frequently Asked Questions

**Why do all the robots fall over at the beginning of training?**

This is expected. The policy starts with randomly initialized parameters, so its initial actions are effectively untrained. Repeated interaction and reward feedback gradually teach it to balance and move.

**How long does it take to learn a usable gait?**

Training time depends strongly on the GPU, number of environments, simulator settings, and reward configuration. On suitable NVIDIA hardware, early walking behavior may emerge within hundreds of iterations, while a mature policy commonly requires several thousand. Treat timing estimates as hardware-specific measurements rather than guarantees.

**Can a policy trained in simulation be deployed directly to the real robot?**

Not safely without validation. The simulation and physical robot differ in actuator dynamics, communication delay, friction, contact behavior, sensor noise, and model parameters. This project uses domain randomization—such as randomized friction and base mass—to reduce that sim-to-real gap, but you should still perform structured evaluation and MuJoCo sim-to-sim testing before any physical deployment. See [`EventCfg`](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py#L115-L184) for the configured randomization events.

**Why can a high training reward still produce a poor robot?**

The policy optimizes exactly what the reward and termination functions measure. If those measurements omit an important behavior—or allow an unintended shortcut—the numeric reward can improve without producing the desired gait. Always evaluate concrete metrics such as command tracking, upright rate, undesirable contacts, energy use, and robustness under controlled test conditions.
