"""FastAPI endpoints for the trained helmet-detection model."""

import base64
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated, AsyncIterator

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from ultralytics import YOLO

from .inference import PROJECT_ROOT, _class_name

MODEL_PATH = PROJECT_ROOT / "weights" / "best.pt"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
DEFAULT_CORS_ORIGINS = "http://localhost:8001,http://127.0.0.1:8001"


class Detection(BaseModel):
    class_name: str
    confidence: float
    box: list[float]


class PredictionResponse(BaseModel):
    detections: list[Detection]
    annotated_image: str


def _predict(model: YOLO, image: np.ndarray, confidence: float) -> PredictionResponse:
    predictions = model.predict(source=image, conf=confidence, verbose=False)
    if not predictions:
        raise RuntimeError("The model returned no prediction results.")

    prediction = predictions[0]
    boxes = prediction.boxes
    detections = []
    if boxes is not None:
        for box in boxes:
            class_id = int(box.cls[0].item())
            detections.append(
                Detection(
                    class_name=_class_name(model.names, class_id),
                    confidence=float(box.conf[0].item()),
                    box=[float(value) for value in box.xyxy[0].tolist()],
                )
            )

    encoded, buffer = cv2.imencode(".jpg", prediction.plot())
    if not encoded:
        raise RuntimeError("Could not encode the annotated image.")

    image_data = base64.b64encode(buffer).decode("ascii")
    return PredictionResponse(
        detections=detections,
        annotated_image=f"data:image/jpeg;base64,{image_data}",
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model weights do not exist: {MODEL_PATH}")
    app.state.model = YOLO(str(MODEL_PATH))
    app.state.inference_lock = Lock()
    yield


app = FastAPI(title="Smart Helmet Detection API", lifespan=lifespan)
cors_origins = [
    origin.strip()
    for origin in os.getenv("HELMET_CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(
    file: Annotated[UploadFile, File(...)],
    confidence: Annotated[float, Query(ge=0, le=1)] = 0.25,
) -> PredictionResponse:
    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")

    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Upload a valid image file.")

    return await run_in_threadpool(
        _predict,
        app.state.model,
        image,
        confidence,
    )
