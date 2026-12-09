import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Enforce single-thread CPU behavior per proposal constraints
torch.set_num_threads(1)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def build_vocab(texts: list[str], max_vocab: int = 8000) -> dict[str, int]:
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, _ in counter.most_common(max(0, max_vocab - 2)):
        vocab[word] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int = 48) -> list[int]:
    ids = [vocab.get(tok, 1) for tok in tokenize(text)][:max_len]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


class TextSentimentDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: dict[str, int], max_len: int = 48):
        self.x = torch.tensor([encode_text(t, vocab, max_len) for t in texts], dtype=torch.long)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def load_sst2_or_fallback():
    try:
        from datasets import load_dataset

        ds = load_dataset("stanfordnlp/sst2")
        train_texts = list(ds["train"]["sentence"])
        train_labels = [int(y) for y in ds["train"]["label"]]
        val_texts = list(ds["validation"]["sentence"])
        val_labels = [int(y) for y in ds["validation"]["label"]]
        return train_texts, train_labels, val_texts, val_labels, "stanfordnlp/sst2"
    except Exception as exc:
        print(f"Falling back to local mini-set ({exc})")
        pos = [
            "great app super fast and helpful",
            "love this update works smoothly every time",
            "clean design and easy to use daily",
            "best experience so far very reliable",
        ] * 40
        neg = [
            "app crashes constantly and loses my data",
            "terrible battery drain and way too slow",
            "confusing layout and buggy after update",
            "not worth it freezes every few minutes",
        ] * 40
        texts = pos + neg
        labels = [1] * len(pos) + [0] * len(neg)
        split = int(0.8 * len(texts))
        return texts[:split], labels[:split], texts[split:], labels[split:], "fallback_local"


class CompactTextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        num_filters: int = 64,
        kernel_size: int = 3,
        num_classes: int = 2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, num_filters, kernel_size=kernel_size, padding=kernel_size // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(num_filters * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x).transpose(1, 2)
        feat = self.relu(self.conv(emb))
        max_pool = torch.amax(feat, dim=2)
        avg_pool = torch.mean(feat, dim=2)
        out = torch.cat([max_pool, avg_pool], dim=1)
        return self.fc(self.dropout(out))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


def get_size_mb(model: nn.Module, tmp_path: Path) -> float:
    torch.save(model.state_dict(), tmp_path)
    size_mb = tmp_path.stat().st_size / (1024 * 1024)
    tmp_path.unlink(missing_ok=True)
    return size_mb


@torch.no_grad()
def measure_single_thread_latency_ms(
    model: nn.Module, sample_x: torch.Tensor, runs: int = 200, warmup: int = 30
) -> float:
    torch.set_num_threads(1)
    model.eval()
    for _ in range(warmup):
        _ = model(sample_x)
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(sample_x)
    return ((time.perf_counter() - t0) * 1000.0) / runs


def train_model(
    model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, epochs: int = 4, lr: float = 1.5e-3
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.size(0)
        val_acc = evaluate(model, val_loader)
        print(f"Epoch {ep}/{epochs} | loss={total_loss / len(train_loader.dataset):.4f} | val_acc={val_acc:.4f}")


def main():
    # Matches Amazano_Review_Project/project_sentiment.py -> Amazano_Review_Project/results
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = out_dir / "_tmp_ckpt.pt"

    train_texts, train_labels, val_texts, val_labels, src_name = load_sst2_or_fallback()
    vocab = build_vocab(train_texts, max_vocab=8000)

    train_ds = TextSentimentDataset(train_texts, train_labels, vocab, max_len=48)
    val_ds = TextSentimentDataset(val_texts, val_labels, vocab, max_len=48)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    model = CompactTextCNN(vocab_size=len(vocab), embed_dim=64, num_filters=64, kernel_size=3)
    train_model(model, train_loader, val_loader, epochs=4, lr=1.5e-3)

    sample_x = torch.randint(0, len(vocab), (1, 48), dtype=torch.long)
    base_acc = evaluate(model, val_loader)
    base_size = get_size_mb(model, tmp_file)
    base_lat = measure_single_thread_latency_ms(model, sample_x)

    # Dynamic INT8 quantization on Linear layers
    dyn_model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    dyn_acc = evaluate(dyn_model, val_loader)
    dyn_size = get_size_mb(dyn_model, tmp_file)
    dyn_lat = measure_single_thread_latency_ms(dyn_model, sample_x)

    # Export baseline to ONNX and verify numerical agreement
    onnx_path = out_dir / "sentiment_baseline.onnx"
    model.eval()
    torch.onnx.export(
        model,
        sample_x,
        str(onnx_path),
        input_names=["input_ids"],
        output_names=["logits"],
        opset_version=13,
    )

    onnx_info = {}
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

        with torch.no_grad():
            pt_out = model(sample_x).detach().numpy()
        ort_out = sess.run(["logits"], {"input_ids": sample_x.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))

        for _ in range(30):
            _ = sess.run(["logits"], {"input_ids": sample_x.numpy()})
        t0 = time.perf_counter()
        runs = 200
        for _ in range(runs):
            _ = sess.run(["logits"], {"input_ids": sample_x.numpy()})
        ort_lat = ((time.perf_counter() - t0) * 1000.0) / runs
        onnx_info = {
            "max_abs_diff": max_diff,
            "within_1e-4": max_diff < 1e-4,
            "single_thread_ort_latency_ms": ort_lat,
        }
    except ImportError:
        onnx_info = {"note": "onnxruntime not installed"}

    metrics = {
        "dataset": src_name,
        "vocab_size": len(vocab),
        "constraints": {"min_accuracy": 0.85, "max_size_mb": 5.0, "max_single_thread_latency_ms": 50.0},
        "baseline": {
            "val_accuracy": round(base_acc, 4),
            "size_mb": round(base_size, 4),
            "single_thread_latency_ms": round(base_lat, 4),
        },
        "dynamic_int8_linear": {
            "val_accuracy": round(dyn_acc, 4),
            "size_mb": round(dyn_size, 4),
            "single_thread_latency_ms": round(dyn_lat, 4),
        },
        "onnx_verification": onnx_info,
    }

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved results to: {out_dir}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()