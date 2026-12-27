"""Load the image model once, then use it for every request. Fill in the TODOs."""
from typing import Any, Dict, List

from PIL import Image


class ModelLoader:
    def __init__(self, model_name: str = "resnet50", device: str = "cpu"):
        """Load the weights. This runs once, when the server starts."""
        self.model_name = model_name
        self.device = device
        # TODO (2): load the model from torchvision with pre-trained weights and move it to the device
        # TODO (2): call .eval(), so layers such as dropout and batch norm behave as they should
        # TODO (2): keep weights.transforms() and weights.meta["categories"] for predict()
        raise NotImplementedError("ModelLoader.__init__")

    def get_model_info(self) -> Dict[str, Any]:
        """Name, device and number of classes, for /info."""
        # TODO (2)
        raise NotImplementedError("ModelLoader.get_model_info")

    def predict(self, image: Image.Image, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return the top_k labels as [{"class": "tabby", "confidence": 0.87}, ...]."""
        # TODO (3): convert to RGB, apply the transform and add a batch dimension
        # TODO (3): run the model inside torch.no_grad()
        # TODO (3): turn the scores into probabilities with softmax and pick the best with topk
        raise NotImplementedError("ModelLoader.predict")
