import io
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from model import analyze_frame, CLASS_NAMES, DEVICE

app = FastAPI(title="Driver Drowsiness Detection API")

# Allow the frontend (served from a different port/file) to call this API.
# For a class project this is fine; tighten allow_origins before any real deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE), "classes": CLASS_NAMES}


@app.post("/predict")
async def predict(file: UploadFile = File(...), debug: bool = False):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file")

    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image")

    result = analyze_frame(image, debug=debug)
    return result


# Run with:  uvicorn main:app --reload --port 8000