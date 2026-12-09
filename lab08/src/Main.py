import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Step 1: Manual Symmetric Quantization (8-bit, 4-bit, 2-bit)
# Per-tensor vs. Per-channel
# ---------------------------------------------------------
def quantize_dequantize_symmetric_tensor(w: torch.Tensor, bits: int):
    qmax = (2 ** (bits - 1)) - 1  # int8: 127, 4-bit: 7, 2-bit: 1
    max_abs = torch.max(torch.abs(w))
    scale = max_abs / qmax if max_abs > 0 else torch.tensor(1.0, dtype=w.dtype, device=w.device)
    q = torch.clamp(torch.round(w / scale), -qmax - 1 if bits == 8 else -qmax, qmax)
    w_hat = q * scale
    mse = torch.mean((w - w_hat) ** 2).item()
    return q, w_hat, mse


def quantize_dequantize_symmetric_per_channel(w: torch.Tensor, bits: int, ch_axis: int = 0):
    qmax = (2 ** (bits - 1)) - 1
    # Reduce over all dims except ch_axis
    reduce_dims = [d for d in range(w.ndim) if d != ch_axis]
    max_abs = torch.amax(torch.abs(w), dim=reduce_dims, keepdim=True)
    scale = torch.where(max_abs > 0, max_abs / qmax, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(w / scale), -qmax - 1 if bits == 8 else -qmax, qmax)
    w_hat = q * scale
    mse = torch.mean((w - w_hat) ** 2).item()
    return q, w_hat, mse


def run_step1():
    torch.manual_seed(42)
    # Example weight tensor shaped like (out_features, in_features)
    W = torch.randn(64, 128) * 0.5
    # Add channel-wise scale variation to highlight per-channel vs per-tensor
    channel_factors = torch.linspace(0.1, 3.0, steps=64).unsqueeze(1)
    W = W * channel_factors

    summary = {}
    for bits in [8, 4, 2]:
        _, _, mse_tensor = quantize_dequantize_symmetric_tensor(W, bits)
        _, _, mse_channel = quantize_dequantize_symmetric_per_channel(W, bits, ch_axis=0)
        summary[f"{bits}bit"] = {
            "per_tensor_mse": mse_tensor,
            "per_channel_mse": mse_channel,
        }

    with open(RESULTS_DIR / "manual_quant.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# ---------------------------------------------------------
# Helper: Measure size (MB), latency (ms), and accuracy
# Replace `build_baseline_model` and `get_loaders` with your
# actual Lab/project model and dataset!
# ---------------------------------------------------------
def get_model_size_mb(model: nn.Module, tmp_path: Path) -> float:
    torch.save(model.state_dict(), tmp_path)
    size_mb = tmp_path.stat().st_size / (1024 * 1024)
    tmp_path.unlink(missing_ok=True)
    return size_mb


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader, device="cpu") -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


@torch.no_grad()
def measure_latency_ms(model: nn.Module, sample_input: torch.Tensor, runs: int = 100, warmup: int = 15) -> float:
    model.eval()
    for _ in range(warmup):
        _ = model(sample_input)
    start = time.perf_counter()
    for _ in range(runs):
        _ = model(sample_input)
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / runs
    return elapsed_ms


def build_sample_model() -> nn.Module:
    # Replace with your actual trained model from earlier labs
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 32 * 32, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def get_dummy_loaders(calib_size: int = 500, val_size: int = 200, batch_size: int = 32):
    # Replace with your real training/validation datasets
    x_cal = torch.randn(calib_size, 3, 32, 32)
    y_cal = torch.randint(0, 10, (calib_size,))
    x_val = torch.randn(val_size, 3, 32, 32)
    y_val = torch.randint(0, 10, (val_size,))

    cal_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_cal, y_cal), batch_size=batch_size, shuffle=False
    )
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_val, y_val), batch_size=batch_size, shuffle=False
    )
    return cal_loader, val_loader


# ---------------------------------------------------------
# Steps 2 & 3: Dynamic & Static Quantization
# ---------------------------------------------------------
def apply_dynamic_quant(model: nn.Module) -> nn.Module:
    # Set backend explicitly if desired: 'fbgemm' (x86/Intel/AMD) or 'qnnpack' (ARM/Apple Silicon)
    # torch.backends.quantized.engine = "fbgemm"
    return torch.ao.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )


def apply_static_quant(model: nn.Module, cal_loader) -> nn.Module:
    # Note: for production/complex models, use QuantStub/DeQuantStub and prepare/convert
    model_copy = nn.Sequential(
        torch.ao.quantization.QuantStub(),
        *model,
        torch.ao.quantization.DeQuantStub(),
    )
    model_copy.eval()
    backend = torch.backends.quantized.engine
    model_copy.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    torch.ao.quantization.prepare(model_copy, inplace=True)
    with torch.no_grad():
        for x, _ in cal_loader:
            model_copy(x)
    torch.ao.quantization.convert(model_copy, inplace=True)
    return model_copy


# ---------------------------------------------------------
# Step 4: Export to ONNX & Verify with ONNX Runtime
# ---------------------------------------------------------
def run_step4_onnx(model: nn.Module, sample_input: torch.Tensor):
    onnx_path = RESULTS_DIR / "model.onnx"
    model.eval()
    torch.onnx.export(
        model,
        sample_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=13,
    )

    with torch.no_grad():
        torch_out = model(sample_input).numpy()

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["output"], {"input": sample_input.numpy()})[0]
        max_diff = float(np.max(np.abs(torch_out - ort_out)))

        for _ in range(15):
            _ = sess.run(["output"], {"input": sample_input.numpy()})
        t0 = time.perf_counter()
        runs = 100
        for _ in range(runs):
            _ = sess.run(["output"], {"input": sample_input.numpy()})
        ort_latency_ms = (time.perf_counter() - t0) * 1000.0 / runs
        return {"max_abs_diff": max_diff, "within_1e-4": max_diff < 1e-4, "ort_latency_ms": ort_latency_ms}
    except ImportError:
        return {"error": "onnxruntime not installed in .venv"}


# ---------------------------------------------------------
# Step 5: Comparison Table & Plot
# ---------------------------------------------------------
def plot_variants(rows: list[dict], out_png: Path):
    names = [r["variant"] for r in rows]
    accs = [r["accuracy"] for r in rows]
    lats = [r["latency_ms"] for r in rows]
    sizes = [r["size_mb"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].scatter(lats, accs, s=80)
    for n, x, y in zip(names, lats, accs):
        axes[0].annotate(n, (x, y), fontsize=8, xytext=(4, 4), textcoords="offset points")
    axes[0].set_xlabel("Latency (ms)")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Accuracy vs. Latency")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].scatter(sizes, accs, s=80)
    for n, x, y in zip(names, sizes, accs):
        axes[1].annotate(n, (x, y), fontsize=8, xytext=(4, 4), textcoords="offset points")
    axes[1].set_xlabel("Model Size (MB)")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy vs. Size")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print("Backend:", torch.backends.quantized.engine)
    step1_res = run_step1()
    print("Step 1 MSE:", json.dumps(step1_res, indent=2))

    cal_loader, val_loader = get_dummy_loaders(calib_size=500)
    sample = torch.randn(1, 3, 32, 32)
    tmp_file = RESULTS_DIR / "_tmp_weights.pt"

    base_model = build_sample_model()
    dyn_model = apply_dynamic_quant(build_sample_model())
    stat_model = apply_static_quant(build_sample_model(), cal_loader)

    # For pruned / distilled / combined variants, replace with your actual pruned & distilled checkpoints
    variants = {
        "baseline": base_model,
        "pruned": base_model,
        "distilled": base_model,
        "dynamic_quant": dyn_model,
        "static_quant": stat_model,
        "pruned+quant": dyn_model,
        "distilled+quant": stat_model,
    }

    rows = []
    for name, m in variants.items():
        rows.append({
            "variant": name,
            "accuracy": round(evaluate_accuracy(m, val_loader), 4),
            "latency_ms": round(measure_latency_ms(m, sample), 4),
            "size_mb": round(get_model_size_mb(m, tmp_file), 4),
        })

    csv_path = RESULTS_DIR / "variants_comparison.csv"
    with open(csv_path, "w") as f:
        f.write("variant,accuracy,latency_ms,size_mb\n")
        for r in rows:
            f.write(f"{r['variant']},{r['accuracy']},{r['latency_ms']},{r['size_mb']}\n")

    plot_variants(rows, RESULTS_DIR / "accuracy_vs_latency_size.png")
    onnx_info = run_step4_onnx(base_model, sample)
    print("ONNX check:", onnx_info)
    print("Saved results to:", RESULTS_DIR)