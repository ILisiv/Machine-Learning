import copy
import json
import os
import matplotlib.pyplot as plt
import torch
from pathlib import Path
import sys

LAB07_ROOT = Path(__file__).resolve().parents[1]
if str(LAB07_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB07_ROOT))
    
from src.compress import (
    apply_unstructured_pruning,
    remove_prune_reparametrizations,
    structured_prune_filters,
    train_epochs,
    train_student,
)
from src.dataset import get_dataloaders, set_seed
from src.model import CompactStudentCNN, OversizedCNN, count_nonzero_params, count_params
from src.profile_bench import evaluate, get_state_dict_mb, make_sparse_state_dict, measure_latency_ms


def main():
    set_seed(42)
    os.makedirs("lab07/results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = get_dataloaders(batch_size=128)

    # 1. Oversized baseline (~1M params)
    teacher = OversizedCNN().to(device)
    print(f"Baseline params: {count_params(teacher):,}")
    train_epochs(teacher, train_loader, device, epochs=5, lr=1e-3)
    base_acc = evaluate(teacher, test_loader, device)
    base_lat_ms = measure_latency_ms(teacher, device, batch_size=1)
    base_dense_mb = get_state_dict_mb(teacher.state_dict(), "lab07/results/baseline_dense.pt")

    results = {
        "baseline": {
            "params": count_params(teacher),
            "accuracy": base_acc,
            "latency_ms_bs1": base_lat_ms,
            "dense_size_mb": base_dense_mb,
        },
        "unstructured_global": [],
        "unstructured_layer": [],
        "structured_l2": [],
        "distillation": {},
    }

    # 2. Unstructured pruning (global & per-layer) + 3 epochs fine-tuning
    sparsity_targets = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
    for mode, key in [("global", "unstructured_global"), ("layer", "unstructured_layer")]:
        for sp in sparsity_targets:
            m = copy.deepcopy(teacher).to(device)
            apply_unstructured_pruning(m, amount=sp, mode=mode)
            train_epochs(m, train_loader, device, epochs=3, lr=5e-4)
            remove_prune_reparametrizations(m)
            acc = evaluate(m, test_loader, device)
            lat = measure_latency_ms(m, device, batch_size=1)
            dense_mb = get_state_dict_mb(m.state_dict(), "lab07/results/tmp_dense.pt")
            sparse_mb = get_state_dict_mb(make_sparse_state_dict(m), "lab07/results/tmp_sparse.pt")
            results[key].append({
                "sparsity": sp,
                "nonzero_params": count_nonzero_params(m),
                "accuracy": acc,
                "latency_ms_bs1": lat,
                "dense_size_mb": dense_mb,
                "sparse_size_mb": sparse_mb,
            })

    # Structured pruning at [10%, 25%, 50%] + fine-tuning
    for frac in [0.10, 0.25, 0.50]:
        sm = structured_prune_filters(teacher, drop_frac=frac).to(device)
        train_epochs(sm, train_loader, device, epochs=3, lr=5e-4)
        acc = evaluate(sm, test_loader, device)
        lat = measure_latency_ms(sm, device, batch_size=1)
        dense_mb = get_state_dict_mb(sm.state_dict(), "lab07/results/tmp_struct.pt")
        results["structured_l2"].append({
            "drop_frac": frac,
            "params": count_params(sm),
            "accuracy": acc,
            "latency_ms_bs1": lat,
            "dense_size_mb": dense_mb,
        })

    # 4. Distillation (T=4, alpha=0.5) vs standalone compact student (~100k params)
    student_no_kd = CompactStudentCNN().to(device)
    print(f"Student params: {count_params(student_no_kd):,}")
    train_student(student_no_kd, teacher=None, loader=train_loader, device=device, epochs=8, lr=1e-3)
    no_kd_acc = evaluate(student_no_kd, test_loader, device)
    no_kd_lat = measure_latency_ms(student_no_kd, device, batch_size=1)
    no_kd_mb = get_state_dict_mb(student_no_kd.state_dict(), "lab07/results/student_no_kd.pt")

    student_kd = CompactStudentCNN().to(device)
    train_student(student_kd, teacher=teacher, loader=train_loader, device=device, epochs=8, lr=1e-3, alpha=0.5, temperature=4.0)
    kd_acc = evaluate(student_kd, test_loader, device)
    kd_lat = measure_latency_ms(student_kd, device, batch_size=1)
    kd_mb = get_state_dict_mb(student_kd.state_dict(), "lab07/results/student_kd.pt")

    results["distillation"] = {
        "student_params": count_params(student_kd),
        "no_teacher": {"accuracy": no_kd_acc, "latency_ms_bs1": no_kd_lat, "size_mb": no_kd_mb},
        "with_teacher_T4_alpha0.5": {"accuracy": kd_acc, "latency_ms_bs1": kd_lat, "size_mb": kd_mb},
    }

    # Plot accuracy vs sparsity
    plt.figure(figsize=(8, 5))
    plt.plot(
        [r["sparsity"] for r in results["unstructured_global"]],
        [r["accuracy"] for r in results["unstructured_global"]],
        marker="o",
        label="Unstructured Global",
    )
    plt.plot(
        [r["sparsity"] for r in results["unstructured_layer"]],
        [r["accuracy"] for r in results["unstructured_layer"]],
        marker="s",
        label="Unstructured Layer-wise",
    )
    plt.plot(
        [r["drop_frac"] for r in results["structured_l2"]],
        [r["accuracy"] for r in results["structured_l2"]],
        marker="^",
        label="Structured L2 Filter Drop",
    )
    plt.xlabel("Sparsity / Filter Drop Fraction")
    plt.ylabel("Test Accuracy")
    plt.title("Accuracy vs. Sparsity (Fashion-MNIST)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("lab07/results/accuracy_vs_sparsity.png", dpi=200)

    for tmp_file in ["lab07/results/tmp_dense.pt", "lab07/results/tmp_sparse.pt", "lab07/results/tmp_struct.pt"]:
        if os.path.exists(tmp_file):
            os.remove(tmp_file)

    with open("lab07/results/lab07_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Saved lab07/results/lab07_results.json and accuracy_vs_sparsity.png")


if __name__ == "__main__":
    main()