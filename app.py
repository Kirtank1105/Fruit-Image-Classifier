from pathlib import Path
import io
import json
import joblib
import numpy as np
from fastapi import FastAPI, File, Request, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fruit_classifier.joblib"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"

app = FastAPI(title="Fruit Image Classifier", version="1.0.0")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

templates = Jinja2Templates(directory=BASE_DIR / "templates")

model = None
class_names = []


def load_artifacts() -> None:
    global model, class_names
    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Model is not trained yet. Run train_model.py first.")
        model = joblib.load(MODEL_PATH)
        class_names = json.loads(CLASS_PATH.read_text(encoding="utf-8"))


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = ImageOps.exif_transpose(image)
    image = image.resize((16, 16))
    image_array = np.array(image, dtype=np.float32).reshape(1, -1) / 255.0
    return image_array


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    try:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={},
        )
    except Exception as e:
        import traceback

        traceback.print_exc()
        return HTMLResponse(f"<h1>Error</h1><pre>{e}</pre>", status_code=500)


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    try:
        load_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected")

    contents = await file.read()
    try:
        image_array = preprocess_image(contents)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read image") from exc

    probabilities = model.predict_proba(image_array)[0]
    top_indices = np.argsort(probabilities)[::-1][:3]
    results = [
        {
            "class": class_names[int(index)],
            "confidence": round(float(probabilities[int(index)]) * 100, 2),
        }
        for index in top_indices
    ]
    return JSONResponse({"results": results})


try:
    load_artifacts()
except FileNotFoundError:
    pass
