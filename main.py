import argparse
import platform
import time


def check_device():
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            return f"GPU ({gpu_name})"
        return "CPU (PyTorch terpasang, GPU tidak aktif)"
    except ImportError:
        return "CPU (PyTorch tidak terpasang)"


def main():
    parser = argparse.ArgumentParser(description="Contoh script uji coba lokal -> Colab")
    parser.add_argument("--name", type=str, default="Percobaan 1", help="Nama eksperimen")
    parser.add_argument("--epochs", type=int, default=3, help="Jumlah epoch simulasi")
    args = parser.parse_args()

    print(f"=== {args.name} ===")
    print(f"Python : {platform.python_version()}")
    print(f"Device : {check_device()}")
    print()

    for epoch in range(1, args.epochs + 1):
        loss = 1.0 / epoch
        print(f"Epoch {epoch}/{args.epochs} - loss: {loss:.4f}")
        time.sleep(0.5)

    print("\nSelesai!")


if __name__ == "__main__":
    main()
