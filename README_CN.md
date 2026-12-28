# SuperMimic for Tiangong3

[English](README.md) | **中文**

面向 **Tiangong3（29 DoF）** 人形机器人的基于世界模型（World-Model BPTT）全身动作跟踪框架，基于 Isaac Lab + Newton / MuJoCo-Warp 构建，支持大规模动作库训练、Sim-to-Real 域随机化与 ONNX 部署导出。

## 效果演示

| 仿真跟踪（实体：策略，蓝色：参考） | 实机部署（Tiangong3 真机） |
| :---: | :---: |
| <img src="docs/tiangong3_dance_tracking.gif" width="420" alt="Simulation Tracking" /> | <img src="docs/tiangong3_real_robot.gif" width="420" alt="Real-Robot Deployment" /> |

## 机器人模型

精简视觉网格（`data/tiangong3_urdf-V3/meshes/`）用于 URDF 可视化与轨迹渲染，碰撞凸包（`data/tiangong3_urdf-V3/meshes_convex/`）用于训练期全身自碰撞检测。

| 视觉模型 | 碰撞模型 |
| :---: | :---: |
| <img src="docs/tiangong3_visual_mesh.png" width="420" alt="Tiangong3 Visual Model" /> | <img src="docs/tiangong3_collision_mesh.png" width="420" alt="Tiangong3 Collision Model" /> |

---

## 快速开始

需要 Linux、NVIDIA GPU（CUDA 12.6+）、`tmux`、`ffmpeg`（用于轨迹渲染）与 Conda（Python 3.12 / PyTorch `2.11+cu130`）。

### 1. 环境配置

```bash
bash tools/setup.sh supermimic
conda activate supermimic
```

### 2. 训练

仓库内置示例动作 `data/motions/new_island_k_end4412_slow0p8.npz`。默认任务为 `tiangong3_tracking`（见 `supermimic/train_cfg.py`，默认 `--motion_dir data/motions`）：

```bash
# 单卡训练（默认直接使用内置示例动作；显存紧张时可调小 --num_envs）
./sm_native.sh train --gpu 0 -d --motion_dir data/motions

# 多卡分布式训练（DDP）
./sm_native.sh train --gpu all -d --motion_dir /path/to/motions
```

<details>
<summary>可配置参数与环境变量说明（亦可运行 <code>./sm_native.sh --help</code> 查看）</summary>

**启动器参数（`./sm_native.sh train ...`）**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--gpu N\|N,M\|all` | `0`（或 `$GPU`） | 指定使用的 GPU；多卡或 `all` 自动启用 DDP 分布式训练 |
| `-d` / `--detach` | 关闭 | 后台 tmux 启动，不自动 attach |
| `--tb_port PORT` | 自动（`16006+`） | 指定绑定在 `127.0.0.1` 的 TensorBoard 端口 |
| `--no_tb` | 关闭 | 关闭自动启动 TensorBoard |

**常用 `train.py` 透传参数**（完整列表可运行 `python supermimic/train.py --help` 查看）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--task NAME` | `tiangong3_tracking` | 指定 `supermimic/train_cfg.py` 中的任务配置 |
| `--motion_dir PATH` | `data/motions` | 动作目录、`.txt` 清单、单动作 `.npz` 或 AllMimic 合集 `.npz` |
| `--num_envs N` | `8192` | **单卡**并行环境数（显存不足时可调为 `2048` / `4096`） |
| `--iterations N` | `1050000` | 总训练迭代次数 |
| `--ckpt_every N` | `2000` | 每隔 N 轮保存一次 checkpoint |
| `--resume PATH` | `None` | 从指定 `last.pt` 或历史实验目录续训 |
| `--experiment_name NAME` | `tiangong3_tracking` | `logs/` 下的实验目录名 |
| `--run_name NAME` | `""` | 追加到本次运行目录名末尾的自定义后缀 |
| `--dynamics NAME` | `wide_dr` | 关节动力学预设（`wide_dr` 或 `identified`） |
| `--dr LIST` | 任务预设 | 覆盖域随机化项（`pd,push,mass,armature,joint_friction,delay,contact` / `all` / `none`） |
| `--dr_curriculum A,B` | `6000,12000` | DR 课程起始轮次（前期项从 `A` 开始，推扰/延迟从 `B` 开始；`none` 关闭） |
| `--seed N` | `0` | 随机种子 |

**常用环境变量**

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `SM_PYTHON` | 当前 `python3` | 指定 tmux 内使用的 Python 解释器路径 |
| `SM_LOAD_WORKERS` | `min(16, cpus/4)` | 大规模动作库并行加载进程数 |
| `SM_REF_MOTION_GPU_GB` | `8` | 动作库体积超过该阈值（GiB）时自动驻留 CPU 锁页内存 |
| `SM_REF_BODY_TABLE_GB` | `8` | 预计算连杆表超过该阈值（GiB）时自动切换在线 FK |
| `SUPERMIMIC_TIANGONG3_EXPANDED_HAND_HULL` | 未设置 | 设为 `1` 开启手部/腕部 1.5 倍碰撞包络防自碰 |
| `SM_NCCL_DEBUG` / `NCCL_IB_DISABLE` | `WARN` / `1` | 多卡 DDP 的 NCCL 日志级别与通信开关 |

</details>

#### 录制训练中从初始化到失败的一个回合

在新启动或恢复的训练命令后追加 `--record_failure_envs 256 --record_failure_min_steps 1`。默认不录制；启用后在 rank 0 监看前 256 个环境，保存首个满足最短步数的失败回合（不含超时、片段结束或 XY 截断），随后释放轨迹缓冲区。500 步时每 256 个环境约需 35 MiB 额外显存。看到 `[capture]` 后，在另一个终端离线渲染，无需停止训练：

```bash
MUJOCO_GL=egl python tools/render_failure.py path/to/run/failure_episode.npz
```

将示例路径换成 `[capture]` 输出的路径。生成同名 MP4、逐帧 CSV、`.reset.png` 和 `.end.png`，默认两倍慢放（`--slow 1` 为原速）。需要 ffmpeg 和 Noto Sans CJK 字体。两个视角分别跟随骨盆 XY。脚底高度是各脚 4 个接地圆柱最低点相对 z=0 的有符号距离：正值离地，负值穿地，不是接触力。CSV 的脚底距离为 mm；`height` 和 `feet_z` 是终止判断使用的骨盆和脚踝跟踪误差，单位 m。第 0 行是首次施加动作前的状态，最后一行是自动重置前的终止状态。

### 3. Sim2Sim 验证与渲染

仓库内置 50k 轮预训练权重（`logs/tiangong3_tracking/pretrained/ckpt_050000.pt`），无需重新训练即可直接体验 Sim2Sim 验证、视频渲染与 ONNX 导出：

```bash
# 独立 CPU MuJoCo（1 kHz 显式 PD）Sim2Sim 闭环验证并录制轨迹
python tools/sim2sim_mujoco.py \
  --ckpt logs/tiangong3_tracking/pretrained/ckpt_050000.pt \
  --motion_dir data/motions/new_island_k_end4412_slow0p8.npz \
  --record sim2sim_traj.npz

# 使用视觉网格将策略（实体）与参考动作（蓝色半透明）渲染为 MP4
MUJOCO_GL=egl python tools/render.py sim2sim_traj.npz sim2sim_demo.mp4
```

### 4. 导出 ONNX

```bash
CUDA_VISIBLE_DEVICES="" python tools/export_onnx.py \
  --ckpt logs/tiangong3_tracking/pretrained/ckpt_050000.pt \
  --motion data/motions/new_island_k_end4412_slow0p8.npz \
  --out logs/tiangong3_tracking/pretrained/exported_policy.onnx
```

---

## 仓库结构

```text
supermimic/
├── train.py          # 世界模型 + BPTT 训练主循环（DDP）
├── train_cfg.py      # 任务配置（tiangong3_tracking）
├── env.py            # Newton / MuJoCo-Warp 向量化环境
├── mdp.py            # 观测、奖励与终止条件
├── dr.py             # 域随机化与课程学习
├── motion.py         # 动作库加载与在线 FK
├── networks.py       # WorldModel / Policy / Critic
└── tiangong3.py      # Tiangong3 资产与动力学参数
logs/
└── tiangong3_tracking/
    └── pretrained/
        └── ckpt_050000.pt  # 50k 轮预训练策略权重（新训练的权重也会保存在 logs/tiangong3_tracking/ 下）
tools/
├── setup.sh          # Conda 环境安装脚本
├── sim2sim_mujoco.py # 独立 CPU MuJoCo Sim2Sim 验证
├── export_onnx.py    # ONNX 导出
└── render.py         # 轨迹渲染
sm_native.sh          # 单卡/多卡训练启动脚本
```

## 动作数据格式（`.npz`）

### AllMimic EVT 多动作合集（50 Hz）

直接将 `--motion_dir` 指向合集文件，不需要拆分，也不要传入它的父目录。原有的单动作 NPZ、目录和 TXT 清单仍按原逻辑加载。

```bash
./sm_native.sh train --gpu 0,1,2,3 -d --num_envs 4096 \
  --motion_dir /path/to/motions_seed_dex_all_filter_evt2_feasible_lafan40.npz \
  --motion_limit_mode raw
```

- 合集需包含 `robot='evt'`、`fps=50`、`joint_names`、`names`、`starts`、`lengths`、`qpos[N,36]` 和 `qvel[N,35]`。根节点为 pelvis，四元数为 `wxyz`，线速度和角速度均在世界坐标系下。
- `--motion_exclude` 正则先匹配合集内的动作名称，然后按 `rank::world_size` 分片。剩余动作数少于卡数时，每卡加载全部剩余动作。
- 大数组使用 `np.savez` 无压缩存储以支持内存映射与分块加载。`raw` 是默认且唯一的参考数据模式：不裁剪关节位置或速度，不因超限过滤动作。仿真器限位和奖励惩罚保持不变。

### 单动作全身格式

加载时按 `fps` 重采样到 50 Hz，包含以下字段：

| 字段 | 形状 | 说明 |
|---|---|---|
| `fps` | `(1,)` | 帧率（如 `50`） |
| `joint_pos` / `joint_vel` | `(T, 29)` | 关节位置 [rad] / 速度 [rad/s] |
| `body_pos_w` / `body_quat_w` | `(T, 30, 3)` / `(T, 30, 4)` | 连杆世界位置 [m] / 四元数 `(w, x, y, z)` |
| `body_lin_vel_w` / `body_ang_vel_w` | `(T, 30, 3)` | 连杆世界线速度 [m/s] / 角速度 [rad/s] |

<details>
<summary>29 DoF 关节顺序（JOINT_NAMES）</summary>

```text
0-5   (左腿) : hip_pitch_l_joint, hip_roll_l_joint, hip_yaw_l_joint,
               knee_pitch_l_joint, ankle_pitch_l_joint, ankle_roll_l_joint
6-11  (右腿) : hip_pitch_r_joint, hip_roll_r_joint, hip_yaw_r_joint,
               knee_pitch_r_joint, ankle_pitch_r_joint, ankle_roll_r_joint
12-14 (腰部) : waist_yaw_joint, waist_roll_joint, waist_pitch_joint
15-21 (左臂) : shoulder_pitch_l_joint, shoulder_roll_l_joint, shoulder_yaw_l_joint,
               elbow_pitch_l_joint, elbow_yaw_l_joint, wrist_pitch_l_joint, wrist_roll_l_joint
22-28 (右臂) : shoulder_pitch_r_joint, shoulder_roll_r_joint, shoulder_yaw_r_joint,
               elbow_pitch_r_joint, elbow_yaw_r_joint, wrist_pitch_r_joint, wrist_roll_r_joint
```

</details>

---

## 致谢与引用

* **方法来源**：*SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*（Qiayuan Liao et al., CoRL 2026, [arXiv:2610.28480](https://arxiv.org/abs/2610.28480), [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic)）。本仓库为独立复现与扩展项目，与原论文作者无隶属关系。
* **上游代码库**：基于 [zita-ch/supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)（Copyright © 2026 ETH Zurich, Chong Zhang）修改而来，并针对 Tiangong3 机器人完成了适配。
* **仿真与物理引擎**：基于 [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab)（BSD-3-Clause）与 [Newton / MuJoCo-Warp](https://github.com/google-deepmind/mujoco_warp)（Apache-2.0）。

## 开源协议

本项目遵循 [MIT License](LICENSE)，版权归属、商标及安全免责声明详见 [NOTICE.md](NOTICE.md#中文声明)。
