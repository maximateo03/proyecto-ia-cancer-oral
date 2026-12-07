"""Benchmark de eficiencia para ViT-Tiny (params, tamano y latencia)."""
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import make_train_val_test_datasets
from model import build_model
from transforms import eval_transform


def main():
    with open("config_tiny.json", encoding="utf-8") as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["num_classes"], pretrained=False, model_name=cfg["model_name"])
    state = torch.load(cfg["checkpoint_path"], map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb = os.path.getsize(cfg["checkpoint_path"]) / (1024 ** 2)
    print("device:", device)
    print("total_params:", total_params)
    print("trainable_params:", trainable)
    print("checkpoint_size_MB: %.2f" % size_mb)

    et = eval_transform()
    _, _, test_ds = make_train_val_test_datasets(cfg["dataset_db"], et, et)

    # latencia batch=1
    loader1 = DataLoader(test_ds, batch_size=1, shuffle=False)
    with torch.no_grad():
        # warmup
        for i, (x, _) in enumerate(loader1):
            if i >= 5:
                break
            model(x.to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 0
        for x, _ in loader1:
            model(x.to(device))
            n += x.size(0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
    ms_per_img = (t1 - t0) * 1000 / n
    print("latency_batch1_ms_per_img: %.3f" % ms_per_img)

    # latencia batch=32
    loader32 = DataLoader(test_ds, batch_size=32, shuffle=False)
    with torch.no_grad():
        for x, _ in loader32:
            model(x.to(device))
            break
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 0
        for x, _ in loader32:
            model(x.to(device))
            n += x.size(0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
    print("latency_batch32_ms_per_img: %.3f" % ((t1 - t0) * 1000 / n))
    print("device_name:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")


if __name__ == "__main__":
    main()
