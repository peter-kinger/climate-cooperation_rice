"""固定已训练策略，运行完整回合并导出气候经济结果。

运行：uv run python -m rllib_cpu.evaluate --run runs/demo --episodes 1
本脚本只推理，不调用 algo.train() 更新网络；重复评估会覆盖现有评估结果。
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import ray
import torch
import yaml
from ray.rllib.algorithms.algorithm import Algorithm
from rllib_cpu.env import RiceEnv
from rllib_cpu.runtime import setup


# ==================== 1. 选择要导出的原始状态 ====================
# 这些名称必须存在于 Rice.global_state；这里只导出列出的变量，
# 不包含完全的变量部分，只是作为记录
KEYS = ["global_temperature", "global_carbon_mass", "gross_output_all_regions",
        "consumption_all_regions", "mitigation_rate_all_regions", "utility_all_regions",
        "social_welfare_all_regions", "capital_all_regions", "labor_all_regions",
        "reward_all_regions"]


def main():
    # ==================== 2. 读取参数与原实验配置 ====================
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--explore", action="store_true", help="Sample policy actions instead of deterministic inference")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")

    # 加载路径
    run = args.run.resolve()
    print(run)

    # 清除上次的原始回合轨迹，避免减少 episodes 后残留旧文件。
    for stale in run.glob("trajectory_*.npz"):
        stale.unlink()

    # 必须使用训练时保存的配置，尤其是谈判开关会影响观察和动作维度。
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))

    # ==================== 3. 注册组件并从磁盘恢复策略 ====================
    setup(config["num_cpus"])
    algo = None

    try:
        # 用实验目录内的相对位置查找检查点，整个实验目录移动后仍可加载。
        algo = Algorithm.from_checkpoint(str(run / "checkpoint"))

        # 分别收集：全球逐年结果、地区逐年结果、每回合所有地区的累计奖励。
        rows, region_rows, rewards = [], [], []
        utility_totals = []  # 原始经济效用与混合训练奖励分别统计。

        # ==================== 4. 固定策略，逐回合运行模拟 ====================
        for episode in range(args.episodes):
            # 各回合设置可复现的采样种子。默认策略为确定性推理，
            # 基础环境也为确定性，因此不同种子不一定产生不同轨迹。
            torch.manual_seed(config["seed"] + episode)
            np.random.seed(config["seed"] + episode)

            # 设置环境
            env = RiceEnv(config["env"])
            obs, _ = env.reset(seed=config["seed"] + episode)

            total = 0.0
            for _ in range(env.env.episode_length):
                # 每个地区用自己的观察调用同一个 regions 策略。
                # 内部可视化是可以自己进行相关更改的
                # explore=False 选确定性动作；--explore 则从策略分布采样。
                actions = {i: algo.compute_single_action(o, policy_id="regions", explore=args.explore)
                           for i, o in obs.items()}

                obs, rew, terminated, _, _ = env.step(actions)
                # 累加各地区训练奖励；beta>0 时包含他区效用，不能当作原始经济收益。
                total += sum(rew.values())
                if terminated["__all__"]:
                    break

            # ==================== 5. 提取本回合状态并检查数值 ====================
            # env 是 RLlib 包装层；env.env 才是保存 global_state 的 Rice 模拟器。
            sim = env.env # 拿到实际的模拟
            # 状态数组第 0 项是初始值；切片保留到最后已执行步骤（含末项）。
            states = {}

            for key in KEYS: # 这样更易读变量信息
                history = sim.global_state[key]["value"]
                states[key] = history[:sim.timestep + 1] # 文章设置后续的模拟步长变化

            # if not all(np.isfinite(value).all() for value in states.values()):
            #     raise ValueError("Non-finite simulation outputs")

            # NPZ 保存选定变量的完整环境步轨迹，包含谈判中间步骤。
            np.savez_compressed(run / f"trajectory_{episode:03d}.npz", **states)

            # ==================== 6. 将环境步转换为经济年份 ====================
            # 就是拿去相关的数值, 因为 timestep 里面其实也包含内部提案的相关记录；
            steps = sim.global_state["activity_timestep"]["value"][:sim.timestep + 1].reshape(-1)

            # 保留初始状态，以及 activity_timestep 刚增加的时刻；排除谈判中间步骤。
            # 把环境步骤转换成经济年份 （实际的步进求解部分）
            selected = [0] + [i for i in range(1, len(steps)) if steps[i] > steps[i - 1]]

            for t in selected: # 按照步骤来选择计算
                year = sim.start_year + int(steps[t]) * sim.dice_constant["xDelta"]
                # 全球温度和碳库取第一个分量（大气）；温度为模型异常值。
                row = {"episode": episode,
                       "year": year,
                       "temperature": float(states["global_temperature"][t].reshape(-1)[0]),
                       "carbon_atmosphere": float(states["global_carbon_mass"][t].reshape(-1)[0])
                       }

                # 所有地区求和 经济量
                # 按照对应和区域计算划分
                for field, key in [("gross_output", "gross_output_all_regions"),
                                   ("consumption", "consumption_all_regions"),
                                   ("utility", "utility_all_regions"),
                                   ("social_welfare", "social_welfare_all_regions")]:
                    # 分别依次添加
                    row[field] = float(states[key][t].sum()) # 计算总和

                # 平均减排率的计算
                # 与 utility 分开：这是本期所有地区的混合训练奖励之和。
                row["training_reward"] = float(states["reward_all_regions"][t].sum())
                row["mean_mitigation"] = float(states["mitigation_rate_all_regions"][t].mean())
                # 计算添加
                rows.append(row)

                # 最难读的这一行，其实只是复制数据、改列名
                # 地区表每行是一个（回合、年份、地区）；utility 是当期效用。
                # 它描述固定策略下的模拟轨迹，不是逐地区随训练迭代变化的学习曲线。
                for i in range(sim.num_regions):
                    # 1. 先记录这行数据属于哪个回合、年份和地区。
                    region_row = {
                        "episode": episode,
                        "year": year,
                        "region_id": i,
                    }

                    # 2. 依次取出地区变量在第 t 步、第 i 个地区的值。
                    for state_name in KEYS:
                        if state_name.endswith("_all_regions"):
                            # 例如 utility_all_regions → 表格中的 utility 列。
                            column_name = state_name.removesuffix("_all_regions")
                            region_value = float(states[state_name][t, i])
                            region_row[column_name] = region_value

                    # 3. 一行记录填写完整后，再加入地区结果表。
                    region_rows.append(region_row)

            utility_totals.append(float(states["utility_all_regions"][selected].sum()))
            rewards.append(total)

        # ==================== 7. 导出 CSV 与回合摘要 ====================
        pd.DataFrame(rows).to_csv(run / "evaluation.csv", index=False)
        pd.DataFrame(region_rows).to_csv(run / "regions.csv", index=False)

        # mean_total_reward：各回合混合训练奖励的平均值，未做 gamma 折扣。
        # final_temperature_mean：结束年份温度异常值，不是相对初始年的温升。
        # 参数文件按字符串排序；该列表用于将内部地区 ID 映射回参数文件。
        summary = {"episodes": args.episodes, "explore": args.explore, "mean_total_reward": float(np.mean(rewards)),
                   "final_temperature_mean": float(np.mean([r["temperature"] for r in rows if r["year"] == sim.end_year])),
                   "region_files_in_agent_order": sorted(f.name for f in (Path(__file__).resolve().parents[1] / "region_yamls").glob("*.yml") if f.name != "default.yml")}
        # 比较 beta 不同的实验应看原始效用，不能直接比较放大后的训练奖励。
        summary["mean_total_utility"] = float(np.mean(utility_totals))
        summary["social_preference_beta"] = config["env"].get("social_preference_beta", 0.0)
        (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(json.dumps(summary, indent=2))
    # ==================== 8. 释放算法与 Ray 资源 ====================
    finally:
        if algo is not None:
            algo.stop() # 释放
        ray.shutdown()


if __name__ == "__main__":
    main()
