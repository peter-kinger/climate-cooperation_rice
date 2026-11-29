"""检查当前 uv 环境能否在 NVIDIA GPU 上执行前向和反向计算。"""
import torch


def main():
    print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run uv sync --locked and check the NVIDIA driver.")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    x = torch.randn(512, 512, device="cuda", requires_grad=True)
    loss = (x @ x.T).square().mean()
    loss.backward()
    torch.cuda.synchronize()
    print(f"Forward/backward OK on {x.device}; loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
