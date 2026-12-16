import numpy as np
from locust import HttpUser, between, task

RNG = np.random.default_rng(99)
SAMPLE_IMAGE = RNG.uniform(0.0, 1.0, size=(28, 28)).astype(np.float32).tolist()


class InferenceUser(HttpUser):
    wait_time = between(0.01, 0.05)

    @task
    def predict_digit(self):
        self.client.post("/predict", json={"image": SAMPLE_IMAGE})