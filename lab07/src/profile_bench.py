import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total


def measure_latency_ms(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 1,
    runs: int = 200,
    warmup: int = 30,
) -> float:
    model.eval()
    dummy = torch.randn(batch_size, 1, 28, 28, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(dummy)
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def get_state_dict_mb(state_dict: dict, path: str) -> float:
    torch.save(state_dict, path)
    return os.path.getsize(path) / (1024 * 1024)


def make_sparse_state_dict(model: nn.Module) -> dict:
    sparse_sd = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point() and v.numel() > 0 and (v == 0).sum().item() > 0:
            sparse_sd[k] = v.to_sparse()
        else:
            sparse_sd[k] = v
    return sparse_sd