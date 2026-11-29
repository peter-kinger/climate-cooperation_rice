# GPU 分支本机验证

日期：2026-11-29。系统：Windows。显卡：NVIDIA GeForce RTX 5070 Ti（16 GB），驱动 610.88。

## 环境与隔离

- Python 3.10.20，Ray 2.40.0，PyTorch 2.7.1+cu128，CUDA 运行库 12.8。
- uv 固定依赖于 uv.lock；项目 .venv 已安装核心依赖和 analysis 依赖组。
- 安装期间使用同一锁文件的 C 盘辅助环境完成测试及短训练；项目内 .venv 又独立通过 CUDA 检查、检查点加载评估、绘图和 Notebook 执行。
- 原 CPU 目录、其 .venv 和运行中的训练未修改，历史 runs 未复制。
- F 盘为 exFAT，不能使用 NTFS 目录链接，也不能与 C 盘缓存硬链接，因此本地 .venv 安装采用文件复制，首次安装耗时较长。

## 已完成检查

1. `python -m rllib_cpu.check_gpu`：真实 CUDA 矩阵前向和反向均通过，设备 cuda:0；项目 .venv 直接使用 uv run 也通过。
2. `python -m pytest -q`：16 passed，覆盖完整回合、动作掩码、谈判经济时间、资本再配置和社会偏好奖励。
3. 无谈判 `configs/gpu.yaml`：1 次 PPO 迭代、400 环境步，网络设备 cuda:0，完整 checkpoint 保存成功；独立进程恢复评估成功。
4. 有谈判 `configs/gpu_bilateral.yaml`：1 次 PPO 迭代、1200 环境步，网络设备 cuda:0，完整 checkpoint 保存成功；通过项目 .venv 独立进程恢复评估成功。
5. 两组分别导出 21 行全球年份结果、567 行地区结果（27 地区），所有数值有限，逐地区效用之和与全球表一致；原始轨迹分别为 21、61 个状态。
6. 两组 plot.py 均生成 analysis.png、regional_mitigation.png、training.png，并查看了无谈判组的全球分析图。
7. 使用项目 .venv 中的 nbclient 顺序执行 RICE_N_analysis.ipynb 全部代码单元格，无执行失败。已执行副本保存在本地 runs/gpu_notebook_verified.ipynb，源 Notebook 保持清空输出便于后续分析。
8. 对比当前 CPU 源码的语法树：rice.py、rice_helpers.py、model.py、env.py、evaluate.py、plot.py 实际逻辑相同；迁移没有改动经济、气候、谈判和奖励规则。

## 结果位置与解释

本机新生成 runs/gpu_smoke 和 runs/gpu_smoke_bilateral；没有搬动 CPU 历史结果。虚拟环境、运行结果和中途安装备份均未纳入 Git。

短训练只验证软件流程，不能证明收敛或谈判有效。训练参数沿用当前 CPU 代码，未进行受控 CPU/GPU 性能对比，不能据此宣称加速。默认 minibatch_size=128 和逐地区评估的小批量调用可能限制 GPU 收益；环境模拟仍由 CPU 执行。

验证期间出现 Ray 旧日志接口弃用提示、缺少 gputil 提示、Ray 2.40 的 CUBLAS_WORKSPACE_CONFIG 格式提示，以及 Windows Notebook 事件循环提示。上述提示未阻止本次完整流程；未修改第三方依赖源码或全局屏蔽警告。
