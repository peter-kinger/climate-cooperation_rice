"""GPU PPO 训练入口：读取配置 → 采样学习 → 保存最终检查点。

运行：uv run python -m rllib_cpu.train --output runs/demo
输出目录必须尚不存在。iterations 是 PPO 迭代数，不是模拟回合数。
"""
import argparse
import csv
import json
from pathlib import Path
import ray
import yaml
from rllib_cpu.runtime import setup, build


def main():
    # ==================== 1. 读取命令行与训练配置 ====================
    parser = argparse.ArgumentParser(description="Train shared GPU PPO policies for RICE-N")
    parser.add_argument("--config", type=Path, default=Path("configs/gpu.yaml"))
    parser.add_argument("--output", type=Path, default=Path("runs/demo"))
    parser.add_argument("--iterations", type=int)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    # 命令行 --iterations 优先于 YAML 中的设置。
    if args.iterations is not None:
        config["iterations"] = args.iterations
    if config["iterations"] < 1:
        parser.error("iterations must be positive")

    # ==================== 2. 创建实验目录，保存实际使用的配置 ====================
    # exist_ok=False 防止无意覆盖已有实验；评估时会读取这里的配置副本。
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    # ==================== 3. 启动 Ray，建立新的 PPO 算法 ====================
    setup(config["num_cpus"]) # 配置相关算法部分
    algo = None # 设置空算法部分
    try:
        algo = build(config)

        # ==================== 4. 训练并逐次记录整体回报 ====================
        with (output / "training.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=["iteration", "env_steps", "episode_reward_mean"])
            writer.writeheader()
            for iteration in range(1, config["iterations"] + 1):
                # 一次调用完成采样与 PPO 更新；样本可能来自多个完整 / 部分回合。

                result = algo.train()
                # 兼容指标位于 env_runners 或顶层两种返回结构。
                # episode_reward_mean 是所有地区、所有步骤的回报之和再跨回合平均，
                # 属于未按 gamma 折扣的统计值；不是逐地区的训练曲线。

                metrics = result.get("env_runners", result)
                row = {"iteration": iteration, "env_steps": result.get("num_env_steps_sampled_lifetime", result.get("timesteps_total", 0)),
                       "episode_reward_mean": metrics.get("episode_reward_mean", result.get("episode_reward_mean"))}
                writer.writerow(row)
                # 及时写入磁盘，便于训练过程中打开 CSV 查看进展。
                fp.flush()
                print(json.dumps(row), flush=True)

        # ==================== 5. 正常结束后保存最终模型 ====================
        # 完整检查点包含策略权重和算法状态，供 evaluate.py 重新加载。
        # 当前只在全部迭代结束后保存，没有周期保存或最佳模型选择逻辑。
        checkpoint = algo.save(str(output / "checkpoint"))
        # 绝对路径只用于提示；评估使用实验目录下的 checkpoint/，便于移动目录。
        (output / "checkpoint_path.txt").write_text(str(checkpoint.checkpoint.path), encoding="utf-8")
        print(f"Saved run: {output}")

    # ==================== 6. 正常结束或异常时释放资源 ====================
    finally:
        if algo is not None:
            algo.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
