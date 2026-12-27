"""Locust load test for the Project 02 model serving API.

Usage
-----
Run a smoke test from your laptop:

    pip install 'locust>=2.20'
    locust -f loadtest/locustfile.py --host https://model-api.example.com

Run headless with explicit load shape:

    locust -f loadtest/locustfile.py \\
        --host https://model-api.example.com \\
        --headless --users 200 --spawn-rate 10 \\
        --run-time 5m --csv loadtest/results/run1

The accompanying README documents test plans (smoke, ramp, soak, spike) and the
results structure stored under ``loadtest/results/``.
"""
from __future__ import annotations

import base64
import os
from locust import HttpUser, between, events, task


# A 32x32 orange square. Set IMAGE_PATH to a real photo to test with realistic payloads.
SAMPLE_PNG = "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKklEQVR42mN4VqFBU8QwasGoBaMWjFowasGoBaMWjFowasGoBaMWDBULAK6KGFv7a/wiAAAAAElFTkSuQmCC"
MODEL_VERSIONS = os.getenv("MODEL_VERSIONS", "latest").split(",")


def load_image() -> str:
    """The image every request sends, as base64."""
    path = os.getenv("IMAGE_PATH")
    if not path:
        return SAMPLE_PNG
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


IMAGE = load_image()


class ModelAPIUser(HttpUser):
    wait_time = between(0.05, 0.30)

    @task(10)
    def predict(self) -> None:
        payload = {
            "instances": [IMAGE],
        }
        with self.client.post(
            "/predict",
            json=payload,
            name="POST /predict",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"unexpected status {response.status_code}")
                return
            try:
                body = response.json()
            except ValueError:
                response.failure("response body was not JSON")
                return
            if "predictions" not in body:
                response.failure("missing 'predictions' in response")

    @task(2)
    def predict_batch(self) -> None:
        payload = {
            "instances": [IMAGE] * 8
        }
        self.client.post("/predict", json=payload, name="POST /predict (batch)")

    @task(1)
    def health(self) -> None:
        self.client.get("/health", name="GET /health")


@events.test_start.add_listener
def _on_start(environment, **_kwargs) -> None:
    print("Load test starting — target:", environment.host)


@events.test_stop.add_listener
def _on_stop(environment, **_kwargs) -> None:
    stats = environment.stats.total
    print(
        f"Done. requests={stats.num_requests} "
        f"failures={stats.num_failures} "
        f"p95={stats.get_response_time_percentile(0.95):.1f}ms "
        f"rps={stats.current_rps:.1f}"
    )
