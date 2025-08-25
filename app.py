# app.py
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import numpy as np
import tensorflow as tf

# Load TensorFlow model
model = tf.keras.models.load_model("heart_tf.keras")

# Load feature order (must match training)
with open("feature_order.txt", "r") as f:
    FEATURES = f.read().strip().split(",")

app = FastAPI()
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "result": None, "proba": None, "error": None}
    )

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    age: float = Form(...),
    sex: float = Form(...),
    cp: float = Form(...),
    trestbps: float = Form(...),
    chol: float = Form(...),
    fbs: float = Form(...),
    restecg: float = Form(...),
    thalach: float = Form(...),
    exang: float = Form(...),
    oldpeak: float = Form(...),
    slope: float = Form(...),
    ca: float = Form(...),
    thal: float = Form(...)
):
    try:
        # Build feature vector in the exact order used during training
        values_map = {
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
            "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
        }
        features = np.array([[values_map[name] for name in FEATURES]], dtype="float32")

        # Predict probability and class
        proba = float(model.predict(features, verbose=0)[0][0])
        pred = 1 if proba >= 0.5 else 0

        result_text = "Heart Disease (High Risk) ❤️" if pred == 1 else "No Heart Disease (Low Risk) ✅"
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "result": result_text,
                "proba": f"{proba:.2f}",
                "error": None
            }
        )
    except Exception as e:
        return templates.TemplateResponse(
            "index.html",
            {"request": request, "result": None, "proba": None, "error": str(e)}
        )
