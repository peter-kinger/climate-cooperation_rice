# RICE-N：RLlib GPU 独立版

本分支提供 CUDA 训练，包含三组研究实验的配置、地区参数、评估工具和通用分析笔记本。CPU 安装及实验专用分析入口见 [CPU 分支](https://github.com/peter-kinger/climate-cooperation_rice/tree/rllib-cpu-standalone)。

GPU 用于共享 PPO 策略网络；Python/NumPy 气候经济环境仍由 CPU 计算。本版保留 `rllib_cpu` 包名以兼容已有命令和检查点，**包名不代表本分支仍是 CPU 训练**。启动时会显示 `Policy network device: cuda:0`。

默认保留原来的 minibatch_size=128，不保证比 CPU 更快；要优化速度，应先测量采样和学习耗时，再统一修改各对照组配置。

环境固定为 Python 3.10、Ray 2.40.0、PyTorch 2.7.1 + CUDA 12.8，适配本机 RTX 5070 Ti。uv 安装 CUDA 运行库，无需另装完整 CUDA Toolkit；需要可用的 NVIDIA 驱动。

## 安装和检查

在 GPU 分支的项目根目录运行：

```powershell
uv sync --locked --group analysis
uv run python -m rllib_cpu.check_gpu
uv run python -m pytest -q
```

使用这里独立的 `.venv`；VS Code 也请选择本目录的 `.venv/Scripts/python.exe`。不要把 CPU 项目的环境复制过来。首次安装需要下载较大的 CUDA 依赖。

## 最短完整流程

```powershell
# 无谈判：训练 → 保存 → 加载评估 → 绘图
uv run python -m rllib_cpu.train --config configs/gpu.yaml --iterations 1 --output runs/gpu_smoke
uv run python -m rllib_cpu.evaluate --run runs/gpu_smoke --episodes 1
uv run python -m rllib_cpu.plot --run runs/gpu_smoke

# 有谈判：再生成 Notebook 默认使用的对照数据
uv run python -m rllib_cpu.train --config configs/gpu_bilateral.yaml --iterations 1 --output runs/gpu_smoke_bilateral
uv run python -m rllib_cpu.evaluate --run runs/gpu_smoke_bilateral --episodes 1
uv run python -m rllib_cpu.plot --run runs/gpu_smoke_bilateral

uv run --group analysis jupyter lab analysis_notebooks/RICE_N_analysis.ipynb
```

训练输出目录必须尚不存在，重复训练请换名称。评估和绘图会覆盖同一个实验目录下对应的导出结果。上面的 1 次迭代仅检查流程，不代表策略收敛或谈判有效。

也可以一键跑单组流程：

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Config configs/gpu.yaml -RunDir runs/quickstart_gpu -Iterations 1
```

## 正式实验

现有实验配置均显式设为 `num_gpus: 1`。`configs/cpu.yaml` 保留兼容文件名，在本分支也使用 GPU；常用入口为 gpu.yaml 和 gpu_bilateral.yaml。奖励、网络、批量和折扣率沿用当前 CPU 代码，没有为了 GPU 改变实验机制。

```powershell
uv run python -m rllib_cpu.train --config configs/experiment01/no_negotiation_long.yaml --output runs/exp01_no_gpu_seed42
uv run python -m rllib_cpu.train --config configs/experiment01/bilateral_long.yaml --output runs/exp01_yes_gpu_seed42
```

- 实验一在 [experiment01](configs/experiment01/) 中配置，比较无谈判与双边谈判及承诺执行。
- 实验二在 [experiment02](configs/experiment02/) 中配置。`capital_redistribution_lambda: 0.5` 保持全球初始资本总量，将各地区人均初始资本向全球平均值拉近一半。
- 实验三在 [experiment03](configs/experiment03/) 中配置。`social_preference_beta: 0.5` 将其他地区平均效用的一半加到本地区效用上，供 PPO 训练。

正式实验结束后，对各目录运行相同的评估和绘图命令，再在通用笔记本中设置 `RUN` 和 `COMPARE_RUN`。GPU 实验宜串行运行。比较 CPU 与 GPU 结果时，记录设备、随机种子、完整经济回合预算和评估方式。

训练仍然**只在正常完成全部迭代后保存 checkpoint**，尚无周期保存或断点续训；直接终止进程可能丢失当前策略。完成提示可用 `train_notify.ps1` 包装训练命令。

## 配置中和硬件相关的参数

```yaml
num_cpus: 2  # 本地 Ray CPU 资源和 Torch CPU 线程数
num_gpus: 1  # GPU 数量
```

`num_gpus` 值 1 使用 GPU，值 0 使用 CPU。本分支默认使用 1；CUDA 不可用时明确报错。`training` 下的 minibatch_size、num_epochs、train_batch_size 是学习参数，会影响实验，不建议在对照组间随意改变。

## 文件与结果

| 文件 | 作用 |
|---|---|
| `rice.py`、`rice_helpers.py` | 气候、经济、贸易、谈判方程及状态更新 |
| `region_yamls/` | 原始地区模型参数 |
| `rllib_cpu/env.py` | RLlib 多智能体环境接口 |
| `rllib_cpu/model.py` | 共享策略网络、价值网络、动作掩码 |
| `rllib_cpu/runtime.py` | Ray 注册、GPU 资源和 PPO 配置 |
| `rllib_cpu/train.py` | 训练、统计和保存模型 |
| `rllib_cpu/evaluate.py` | 加载固定策略，导出完整回合 |
| `rllib_cpu/plot.py` | 从 CSV 绘制结果，不启动 Ray |
| `analysis_notebooks/RICE_N_analysis.ipynb` | 逐步读取数据、地区动作/效用/产出与两组比较 |
| `doc/` | 已有 draw.io 调用关系和运行逻辑图 |

每个新实验在 `runs/<名称>/` 中保存 config.yaml、training.csv、checkpoint/；评估再生成 evaluation.csv、regions.csv、summary.json、trajectory_*.npz；绘图生成 analysis.png、regional_mitigation.png、training.png。runs、虚拟环境和生成图片不提交到 Git。

`utility` 是原始当期消费效用。`reward` 是加入社会偏好后的训练奖励，β = 0 时等于原始效用。跨 β 比较用原始效用。评估默认执行确定性策略，添加 `--explore` 可对固定策略的动作分布采样。

本机 CUDA 检查、训练与检查点恢复记录见 [GPU 验证记录](docs/gpu_verification.md)。

本项目是基于原作者环境的 RLlib PPO 改造，所有地区共享网络参数；不是原论文训练结果的直接复现，也不是带集中式全局 critic 的 MAPPO。
