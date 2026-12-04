import json
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from nn_model import NeuralNetwork

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "artifacts" / "iris_from_scratch_nn.joblib"
VIZ_PATH = BASE_DIR / "artifacts" / "network_viz.json"
STATIC_DIR = BASE_DIR / "static"

DEFAULT_PRESETS = {
    "Setosa": {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
        "true_species": "Setosa",
    },
    "Versicolor": {
        "sepal_length": 7.0,
        "sepal_width": 3.2,
        "petal_length": 4.7,
        "petal_width": 1.4,
        "true_species": "Versicolor",
    },
    "Virginica": {
        "sepal_length": 6.3,
        "sepal_width": 3.3,
        "petal_length": 6.0,
        "petal_width": 2.5,
        "true_species": "Virginica",
    },
}

app = FastAPI(title="Iris From-Scratch MLP Visualizer")

viz_data: dict = {}
if VIZ_PATH.exists() and VIZ_PATH.stat().st_size > 0:
    try:
        with open(VIZ_PATH, "r", encoding="utf-8") as f:
            viz_data = json.load(f)
    except json.JSONDecodeError:
        viz_data = {}

loaded_from_artifact = False
if BUNDLE_PATH.exists() and BUNDLE_PATH.stat().st_size > 0:
    try:
        bundle = joblib.load(BUNDLE_PATH)
        nn = NeuralNetwork.from_artifact(bundle)
        target_names = bundle.get("target_names", ["Setosa", "Versicolor", "Virginica"])
        final_loss = float(bundle.get("final_loss", viz_data.get("loss", 0.12)))
        final_accuracy = float(bundle.get("final_accuracy", viz_data.get("accuracy", 0.96)))
        loaded_from_artifact = True
    except Exception:
        loaded_from_artifact = False

if not loaded_from_artifact:
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder

    iris = load_iris()
    X_train, _, y_train_raw, _ = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )
    y_train = OneHotEncoder(sparse_output=False).fit_transform(y_train_raw.reshape(-1, 1))
    nn = NeuralNetwork(4, 8, 3, learning_rate=0.04, epochs=500)
    nn.train(X_train, y_train)
    target_names = ["Setosa", "Versicolor", "Virginica"]
    final_loss = nn.loss_history[-1]
    final_accuracy = nn.accuracy_history[-1]

if BUNDLE_PATH.exists():
    bundle = joblib.load(BUNDLE_PATH)
    nn = NeuralNetwork.from_artifact(bundle)
    target_names = bundle.get("target_names", ["Setosa", "Versicolor", "Virginica"])
    final_loss = float(bundle.get("final_loss", viz_data.get("loss", 0.12)))
    final_accuracy = float(bundle.get("final_accuracy", viz_data.get("accuracy", 0.96)))
else:
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder

    iris = load_iris()
    X_train, _, y_train_raw, _ = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )
    y_train = OneHotEncoder(sparse_output=False).fit_transform(y_train_raw.reshape(-1, 1))
    nn = NeuralNetwork(4, 8, 3, learning_rate=0.04, epochs=500)
    nn.train(X_train, y_train)
    target_names = ["Setosa", "Versicolor", "Virginica"]
    final_loss = nn.loss_history[-1]
    final_accuracy = nn.accuracy_history[-1]


class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., ge=0.0, le=15.0)
    sepal_width: float = Field(..., ge=0.0, le=15.0)
    petal_length: float = Field(..., ge=0.0, le=15.0)
    petal_width: float = Field(..., ge=0.0, le=15.0)


@app.get("/api/meta")
def get_meta():
    presets = viz_data.get("presets") or DEFAULT_PRESETS
    loss_hist = viz_data.get("loss_history") or [round(v, 4) for v in nn.loss_history[::25]]
    return {
        "input_size": nn.input_size,
        "hidden_size": nn.hidden_size,
        "output_size": nn.output_size,
        "epochs": int(viz_data.get("epochs", nn.epochs)),
        "loss": round(float(viz_data.get("loss", final_loss)), 4),
        "accuracy": round(float(viz_data.get("accuracy", final_accuracy)), 4),
        "loss_history": loss_hist,
        "presets": presets,
        "W1": nn.W1.tolist(),
        "W2": nn.W2.tolist(),
    }


@app.post("/predict")
def predict(payload: IrisFeatures):
    try:
        X = np.array(
            [[
                payload.sepal_length,
                payload.sepal_width,
                payload.petal_length,
                payload.petal_width,
            ]],
            dtype=float,
        )
        probs = nn.forward(X)[0]
        pred_idx = int(np.argmax(probs))

        a1 = nn.a1[0]
        a1_norm = np.clip(a1 / (np.max(a1) + 1e-6), 0.0, 0.99)

        return {
            "prediction": target_names[pred_idx],
            "class_id": pred_idx,
            "confidence_pct": round(float(probs[pred_idx]) * 100.0, 1),
            "probabilities": {
                name: round(float(p), 4) for name, p in zip(target_names, probs)
            },
            "input_nodes": [round(float(v), 1) for v in X[0]],
            "hidden_nodes": [round(float(v), 2) for v in a1_norm],
            "output_nodes": [round(float(p), 2) for p in probs],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))