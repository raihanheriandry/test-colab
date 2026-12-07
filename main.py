import argparse
import json
import os
import platform
import time

import matplotlib.pyplot as plt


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
    parser.add_argument("--epochs", type=int, default=5, help="Jumlah epoch simulasi")
    parser.add_argument("--out-dir", type=str, default="results", help="Folder output grafik & metrik")
    args = parser.parse_args()

    device = check_device()
    print(f"=== {args.name} ===")
    print(f"Python : {platform.python_version()}")
    print(f"Device : {device}\n")

    epochs = []
    losses = []
    for epoch in range(1, args.epochs + 1):
        loss = 1.0 / epoch
        epochs.append(epoch)
        losses.append(round(loss, 4))
        print(f"Epoch {epoch}/{args.epochs} - loss: {loss:.4f}")
        time.sleep(0.3)

    os.makedirs(args.out_dir, exist_ok=True)

    # Simpan ringkasan metrik
    metrics = {
        "name": args.name,
        "device": device,
        "python": platform.python_version(),
        "epochs": epochs,
        "losses": losses,
        "final_loss": losses[-1],
    }
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Simpan grafik loss
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, losses, marker="o", linewidth=2)
    plt.title(f"Training Loss - {args.name} ({device})")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plot_path = os.path.join(args.out_dir, "loss_curve.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print(f"\nSelesai! Hasil disimpan ke '{args.out_dir}/'")


if __name__ == "__main__":
    main()
