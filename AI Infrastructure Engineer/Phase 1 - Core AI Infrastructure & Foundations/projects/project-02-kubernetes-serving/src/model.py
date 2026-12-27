"""Lightweight PyTorch ``ModelLoader`` used by the project-02 application.

Loads ResNet50 with pre-trained weights, turns base64 images into a batch and
returns the best label for each one.
"""

from __future__ import annotations

import base64
import io
import logging
import time
from typing import Any, Dict, List

import torch
from PIL import Image
from torchvision import models

logger = logging.getLogger(__name__)


WEIGHTS = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V2),
}


def decode_image(instance: Any) -> Image.Image:
    """Turn one base64 string into an RGB image. Raises ValueError for anything else."""
    if not isinstance(instance, str):
        raise ValueError("Each instance must be a base64-encoded image")
    try:
        return Image.open(io.BytesIO(base64.b64decode(instance, validate=True))).convert("RGB")
    except Exception as exc:  # bad base64, not an image, damaged or oversized file
        raise ValueError("An instance is not a readable image") from exc


class ModelLoader:
    """Loads and manages torchvision ResNet50 classifier."""

    def __init__(
        self,
        model_name: str = "resnet50",
        version: str = "1.0",
        load_seconds: float = 1.0,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.version = version
        self.load_seconds = load_seconds
        self.device = torch.device(device)
        self.model: Any = None
        self.transform: Any = None
        self.labels: List[str] = []
        self._loaded: bool = False

    def load(self) -> "ModelLoader":
        """Load pre-trained model weights from torchvision."""
        logger.info(
            "Loading model '%s' version=%s on device=%s ...",
            self.model_name,
            self.version,
            self.device,
        )
        start = time.time()

        # Simulate the model initialization latency window
        if self.load_seconds > 0:
            time.sleep(self.load_seconds)

        try:
            if self.model_name not in WEIGHTS:
                logger.warning(
                    "Unsupported model '%s'. Defaulting to ResNet50.", self.model_name
                )
            build, weights = WEIGHTS.get(self.model_name, WEIGHTS["resnet50"])
            self.model = build(weights=weights).to(self.device)
            self.transform = weights.transforms()  # the same resize and normalize used in training
            self.labels = weights.meta["categories"]
            self.model.eval()
            self._loaded = True
            logger.info(
                "Model '%s' loaded successfully in %.2fs",
                self.model_name,
                time.time() - start,
            )
            return self
        except Exception as e:
            logger.error("Failed to load model weights: %s", e)
            raise

    def is_ready(self) -> bool:
        return self._loaded

    def predict(self, instances: List[Any]) -> List[Dict[str, Any]]:
        """Classify a batch of base64 images. Raises ValueError if one can't be read."""
        if not self._loaded or self.model is None:
            raise RuntimeError("Model is not loaded; call load() first.")

        batch_size = len(instances)
        logger.info("Running inference on a batch of %d", batch_size)
        batch = torch.stack([self.transform(decode_image(i)) for i in instances]).to(self.device)

        start_time = time.time()
        try:
            with torch.no_grad():
                outputs = self.model(batch)
                # Apply softmax to calculate prediction probabilities
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                # Obtain top prediction index and confidence value
                top_prob, top_indices = torch.max(probabilities, dim=1)

            # Map outputs back to user responses
            predictions = []
            for idx, prob in zip(top_indices, top_prob):
                predictions.append(
                    {
                        "class_idx": int(idx.item()),
                        "label": self.labels[int(idx.item())],
                        "confidence": round(float(prob.item()), 4),
                    }
                )

            logger.info("Inference completed in %.3fs", time.time() - start_time)
            return predictions
        except Exception as e:
            logger.error("Inference execution failed: %s", e)
            raise
