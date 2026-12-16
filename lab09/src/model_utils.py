import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np
from scipy.stats import ks_2samp

LAB09_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB09_DIR / "results"
LOGS_DIR = LAB09_DIR / "logs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


class DummyDigitModel:
    """Replace `load_model()` with your actual saved model (e.g., PyTorch/Keras/ONNX)."""

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        # batch shape: (N, 28, 28), float32
        rng = np.random.default_rng(42)
        logits = rng.normal(size=(batch.shape[0], 10)).astype(np.float32)
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def load_model(model_path: str | None = None):
    # TODO: Load your Lab 8/9 serialized model artifact here once at startup
    _ = model_path
    return DummyDigitModel()


def preprocess_and_validate(raw_image: Any) -> np.ndarray:
    """Validate input is a 28x28 float32 array with values in [0.0, 1.0]."""
    try:
        arr = np.asarray(raw_image, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("Input image must be convertible to float32 array.") from exc

    if arr.ndim != 2 or arr.shape != (28, 28):
        raise ValueError(f"Expected input shape (28, 28), got {arr.shape}.")

    if not np.isfinite(arr).all():
        raise ValueError("Input image contains NaN or Inf values.")

    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(
            f"Input values must be normalized in [0.0, 1.0], got range [{arr.min()}, {arr.max()}]."
        )

    return arr.astype(np.float32, copy=False)


def compute_input_hash(arr_28x28: np.ndarray) -> str:
    return hashlib.sha256(arr_28x28.tobytes()).hexdigest()[:16]


def detect_drift_ks(
    reference_samples: np.ndarray,
    current_samples: np.ndarray,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Compare flattened distributions using two-sample KS test (alert if p < 0.01)."""
    ref_flat = np.asarray(reference_samples, dtype=np.float32).ravel()
    cur_flat = np.asarray(current_samples, dtype=np.float32).ravel()
    stat, p_value = ks_2samp(ref_flat, cur_flat)
    return {
        "ks_statistic": float(stat),
        "p_value": float(p_value),
        "alpha": float(alpha),
        "drift_alert": bool(p_value < alpha),
    }


def save_json_result(filename: str, payload: dict[str, Any]) -> Path:
    out_path = RESULTS_DIR / filename
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path