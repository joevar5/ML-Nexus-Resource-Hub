"""Simple Model API: your starting point.

It already runs, so start here and check that /health answers:

    python app.py
    curl http://localhost:5000/health

Then work through the TODOs. The number in brackets is the milestone in the brief.
On a Mac, AirPlay may be using port 5000. If so: API_PORT=5050 python app.py
"""
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from config import get_settings
from model_loader import ModelLoader

settings = get_settings()
logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

model_loader: Optional[ModelLoader] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once when the server starts, before the first request."""
    global model_loader
    try:
        model_loader = ModelLoader(settings.model_name, settings.model_device)
    except NotImplementedError:
        logger.warning("ModelLoader is not written yet, so /info and /predict won't work")
    yield


app = FastAPI(title="Simple Model API", lifespan=lifespan)


@app.get("/health")
def health() -> Dict[str, Any]:
    """Is the server up, and is the model ready?"""
    return {"status": "healthy", "model_loaded": model_loader is not None, "timestamp": time.time()}


@app.get("/info")
def info() -> Dict[str, Any]:
    """Which model is running?"""
    # TODO (2): return model_loader.get_model_info(), or a 503 if the model isn't loaded
    raise HTTPException(501, "TODO: /info")


@app.post("/predict")
def predict(file: UploadFile = File(...), top_k: int = Form(5)) -> Dict[str, Any]:
    """Take one image and return the most likely labels."""
    # TODO (3): read the file, open it with PIL, call model_loader.predict and return the result
    # TODO (4): answer with a clear 4xx error for a wrong file type, an empty file,
    #           a file above settings.max_file_size, or a top_k outside 1 to 10
    raise HTTPException(501, "TODO: /predict")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port)
