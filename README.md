# RICE-N：RLlib CPU 独立版

本项目模拟多个地区的储蓄、减排、贸易与气候谈判，并使用共享策略的多智能体强化学习训练决策。本分支使用 CPU，支持 Windows PowerShell 与 uv。需要 NVIDIA CUDA 训练时，使用 [GPU 分支](https://github.com/peter-kinger/climate-cooperation_rice/tree/rllib-gpu-standalone)。

## 与原版的区别

- 保留 `rice.py`、`rice_helpers.py` 中的模型方程、地区参数、地区字典排序和效用奖励。
- Gym 改为 Gymnasium；适配新版 RLlib 的 reset/step 接口。
- 原版 Ray 1.0/A2C 改为固定 Ray 2.40/PPO，网络采用两层 128 单元 Tanh，保留动作掩码。因此本版不是原版 A2C 训练结果的直接复现。
- 所有地区共享一个策略网络，各地区观察中包含地区标识。
- 使用本地 CPU 训练和评估，提供 Jupyter 笔记本分析气候、地区行动和原始效用。

## 一键跑完整流程

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -RunDir runs/quickstart -Iterations 1
```

依次安装环境、测试、短训练、从磁盘加载评估、绘图。正式训练可将 `-Iterations` 改为 100 或更多。输出目录必须尚不存在。

## 1. 创建本地环境

在项目根目录运行（目录有空格，请使用引号）：

```powershell
uv sync --locked
```

uv 自动选择 Python 3.10，并创建项目内 `.venv`。Torch 从官方 CPU 源安装；无需 CUDA。无需手动激活环境，后续命令使用 `uv run`。首次安装需要联网。

## 2. 测试模型

```powershell
uv run pytest -q
```

测试分别跑完关闭谈判的 20 步与开启谈判的 60 步，并检查动作约束、观察空间、奖励有限性、结束年份、初始资本再配置和社会偏好奖励。

## 3. 训练

先做一次短训练，确认流程：

```powershell
uv run python -m rllib_cpu.train --iterations 1 --output runs/demo
```

使用默认配置训练：

```powershell
uv run python -m rllib_cpu.train --config configs/cpu.yaml --output runs/experiment01
```

每次使用新的输出目录，避免覆盖已有实验。默认 100 次 PPO 迭代；`--iterations` 可覆盖配置。所有环境采样在本地进程运行，GPU 数量固定为 0。训练正常完成后保存最终检查点。

## 4. 重新加载与评估

训练结束后，可关闭终端，再在新终端进入项目执行：

```powershell
uv run python -m rllib_cpu.evaluate --run runs/demo --episodes 1
```

这会从磁盘重新加载完整 RLlib checkpoint，再运行环境；不会继续训练。默认选择确定性动作。多次确定性评估通常得到相同轨迹；需要策略采样差异时使用：

```powershell
uv run python -m rllib_cpu.evaluate --run runs/demo --episodes 5 --explore
```

重复评估会覆盖该目录的评估表和 summary。checkpoint 采用运行目录下的相对位置，整个运行文件夹可移动。仅加载自己信任的模型文件。

## 5. 绘图分析

```powershell
uv run python -m rllib_cpu.plot --run runs/demo
```

输出：

| 文件 | 内容 |
|---|---|
| config.yaml | 本次训练的实际配置 |
| checkpoint/ | 完整 RLlib 模型与优化器检查点 |
| checkpoint_path.txt | 保存时的检查点位置，仅供参考 |
| training.csv | 每次训练的环境步数与平均回合奖励 |
| evaluation.csv | 各年份全球气温、碳、产出、消费、减排、福利 |
| regions.csv | 各地区逐年经济、人口、资本、效用、减排 |
| trajectory_*.npz | 每回合一份原始数组，含初始状态和谈判中间步骤 |
| summary.json | 评估摘要与内部地区 ID 对应的参数文件顺序 |
| analysis.png | 全球气候经济六面板图 |
| regional_mitigation.png | 各地区减排率曲线 |
| training.png | 训练奖励曲线 |

评估表只保留初始状态与真正推进经济年份的步骤，避免把谈判步骤当作新增年份。初始时刻的产出、消费等流量由原模型初始化为零。温度表示模型温度异常值；经济量保留模型单位，不自行转换为现实货币。

短训练只证明软件流程可运行，不证明策略已收敛。比较谈判制度时，应分别训练、使用多个随机种子，并保持训练预算一致；不得仅凭单次奖励曲线得出合作机制有效的结论。

## 三组实验与笔记本

| 实验 | 比较内容 | 配置 |
|---|---|---|
| 实验一 | 原始资本和奖励下，比较无谈判与双边谈判及承诺执行 | [experiment01](configs/experiment01/) |
| 实验二 | 保持全球初始资本总量，设置 λ = 0.5 后比较有无谈判 | [experiment02](configs/experiment02/) |
| 实验三 | 奖励加入其他地区平均效用，设置 β = 0.5 后比较有无谈判 | [experiment03](configs/experiment03/) |

```powershell
uv sync --locked --group analysis
uv run --group analysis jupyter lab analysis_notebooks
```

通用笔记本的 `RUN` 和 `COMPARE_RUN` 指向已经完成评估的目录。实验笔记本在开头用 `RUNS` 指定分析对象。实验一笔记本读取本地模型检查点和评估摘要，生成确定性与策略采样评估。先运行实验一，再运行实验二和三的笔记本，后两者使用实验一生成的确定性基线以及对应实验目录里的确定性评估表。训练目录和生成的图表均保存在本地。

模型中的 `utility` 是地区原始消费效用，`social_welfare` 记录时间折扣效用。训练使用经济行动阶段奖励 `本地效用 + β × 其他地区平均效用`。跨 β 比较经济结果时使用原始效用，因为奖励总和会随 β 改变尺度。采样回合衡量同一策略的执行波动。比较实验时，以完整经济回合核对训练预算，分别记录训练随机种子和评估方式。

## 配置

编辑 `configs/cpu.yaml`：

- `seed`：训练随机种子。
- `iterations`：训练迭代数。
- `num_cpus`：Ray CPU 资源和 Torch 线程数。
- `env.negotiation_on`：是否开启“提案→接受/拒绝→经济气候模拟”。
- `env.num_discrete_action_levels`：动作离散档位。
- `env.capital_redistribution_lambda`：向按人口分配的初始资本配置移动的比例。默认 0，范围 0 到 1。
- `env.social_preference_beta`：其他地区平均原始效用在训练奖励中的权重。默认 0。
- `training.train_batch_size`：每次训练的环境步数，所有地区共享策略。
- `training.minibatch_size`、`num_epochs`、`lr`、`gamma`：PPO 批量、更新轮数、学习率和折扣率。

`region_yamls/default.yml` 设置起始年份 2015、每经济步骤 5 年、20 个经济步骤。地区 `.yml` 覆盖默认参数。地区文件按字符串排序加载，因此内部 ID 不等于文件编号，不要重命名文件来重新排序。

## 文件结构与逻辑

```text
configs/cpu.yaml       训练与环境配置
region_yamls/          全球与地区校准参数
rice.py               原始气候经济与谈判模拟
rice_helpers.py       经济气候公式与参数读取
rllib_cpu/
  env.py              Gymnasium 多智能体环境适配
  model.py            共享 actor/critic 与动作掩码
  runtime.py          CPU Ray 运行时与 PPO 配置
  train.py            训练、指标记录与检查点保存
  evaluate.py         模型重新加载、轨迹导出与评估摘要
  plot.py             CSV 结果可视化
 tests/test_env.py     环境和谈判约束测试
run_all.ps1           Windows 一键完整运行
pyproject.toml        直接依赖与 CPU Torch 源
uv.lock               精确依赖锁定
```

调用流程：参数 → Rice.reset → 地区观察 → 共享策略选择动作 → Rice.step → 更新经济、贸易、排放与气候 → 计算训练奖励 → PPO 更新。

## 来源与许可证

基于 MILA / Salesforce 的 RICE-N climate-cooperation-competition。原始许可证及引用信息保存在 `LICENSE.txt` 与 `CITATION.cff`。原版文件可通过 Git 的原分支查看；当前分支是 CPU 整理版。

本机验证记录见 [docs/verification.md](docs/verification.md)。
