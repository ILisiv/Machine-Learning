from fastapi.testclient import TestClient
import numpy as np
import pytest

try:
    from lab09.src.app import app
    from lab09.src.model_utils import (
        detect_drift_ks,
        preprocess_and_validate,
        save_json_result,
    )
except ImportError:
    from app import app
    from model_utils import (
        detect_drift_ks,
        preprocess_and_validate,
        save_json_result,
    )


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_preprocess_valid():
    img = np.linspace(0.0, 1.0, 28 * 28, dtype=np.float32).reshape(28, 28)
    out = preprocess_and_validate(img)
    assert out.shape == (28, 28)
    assert out.dtype == np.float32


@pytest.mark.parametrize(
    "bad_input",
    [
        np.zeros((28, 27), dtype=np.float32),
        np.zeros((1, 28, 28), dtype=np.float32),
        np.full((28, 28), 1.5, dtype=np.float32),
        np.full((28, 28), -0.1, dtype=np.float32),
        np.full((28, 28), np.nan, dtype=np.float32),
    ],
)
def test_preprocess_invalid_returns_value_error(bad_input):
    with pytest.raises(ValueError):
        preprocess_and_validate(bad_input)


def test_health_and_predict_endpoints(client):
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    valid_img = np.random.default_rng(0).uniform(0.0, 1.0, size=(28, 28)).tolist()
    pred_resp = client.post("/predict", json={"image": valid_img})
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert len(body["probabilities"]) == 10
    assert 0 <= body["prediction"] <= 9

    bad_resp = client.post("/predict", json={"image": [[0.5] * 28] * 27})
    assert bad_resp.status_code == 400


def test_regression_on_1000_images(client):
    # TODO: Replace synthetic 1000 test images/labels with your fixed 1000 test set & Lab 8 accuracy
    rng = np.random.default_rng(123)
    x_test = rng.uniform(0.0, 1.0, size=(1000, 28, 28)).astype(np.float32)
    y_test = rng.integers(0, 10, size=1000)
    lab8_accuracy = 0.0  # Set to your actual Lab 8 accuracy, e.g. 0.96
    threshold = lab8_accuracy - 0.02

    correct = 0
    for img, label in zip(x_test, y_test):
        resp = client.post("/predict", json={"image": img.tolist()})
        assert resp.status_code == 200
        if resp.json()["prediction"] == int(label):
            correct += 1

    acc = correct / len(y_test)
    assert acc >= threshold, f"Accuracy {acc:.4f} below threshold {threshold:.4f}"


def test_drift_detection_and_save_results():
    rng = np.random.default_rng(7)
    ref = rng.beta(0.5, 2.0, size=(500, 28, 28)).astype(np.float32)
    shifted = np.clip(ref + 0.35, 0.0, 1.0)

    drift_info = detect_drift_ks(ref, shifted, alpha=0.01)
    assert drift_info["drift_alert"] is True

    out_path = save_json_result("drift_check.json", drift_info)
    assert out_path.exists()