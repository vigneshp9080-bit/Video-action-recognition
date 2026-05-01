# app.py  (complete file — replace your backend/app.py with this)
import io
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn
from PIL import Image

app = FastAPI(title="Inference Compatibility API")

# CORS (allow frontend to call this local server)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- CLASS NAMES (update if you have different classes) ---
CLASS_NAMES = ["angry","confused","disgust","fear","happy","neutral","sad","shy","surprise"]

class PredResponse(BaseModel):
    label: str
    index: int
    confidence: float

@app.get("/")
def root():
    return {"message": "Backend OK"}

@app.get("/classes")
def get_classes():
    return {"classes": CLASS_NAMES}

# ------------- Predict image -------------
@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    # Validate file can be opened as an image
    try:
        contents = await file.read()
        Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Bad image: {e}")

    # --- Fake inference (replace with real model inference) ---
    fake_label = "Running"
    try:
        fake_index = CLASS_NAMES.index(fake_label)
    except ValueError:
        fake_index = 0
    fake_conf = 0.87
    # --- end fake inference ---

    response = {
        "label": fake_label,
        "index": int(fake_index),
        "confidence": float(fake_conf),
        "prediction": fake_label,
        "filename": file.filename,
        "conf": float(fake_conf)
    }
    return JSONResponse(response)

# ------------- Predict video -------------
@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)):
    # we are not parsing video here; simply respond for frontend compatibility
    fake_label = "Walking"
    try:
        fake_index = CLASS_NAMES.index(fake_label)
    except ValueError:
        fake_index = 0
    fake_conf = 0.78

    response = {
        "label": fake_label,
        "index": int(fake_index),
        "confidence": float(fake_conf),
        "prediction": fake_label,
        "filename": file.filename,
        "conf": float(fake_conf)
    }
    return JSONResponse(response)

# ------------- Predict webcam frame (base64) -------------
@app.post("/predict/frame")
async def predict_frame(payload: dict):
    b64 = payload.get("b64", "")
    if not b64:
        raise HTTPException(status_code=400, detail="Missing 'b64' in payload")

    fake_label = "Happy"
    try:
        fake_index = CLASS_NAMES.index(fake_label)
    except ValueError:
        fake_index = 0
    fake_conf = 0.66

    response = {
        "label": fake_label,
        "index": int(fake_index),
        "confidence": float(fake_conf),
        "prediction": fake_label,
        "filename": "webcam",
        "conf": float(fake_conf)
    }
    return JSONResponse(response)

# ------------- Run server -------------
if __name__ == "__main__":
    print("Starting uvicorn on 127.0.0.1:5000")
    uvicorn.run("app:app", host="127.0.0.1", port=5000, log_level="info")
