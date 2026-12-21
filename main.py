"""
Сервер (REST API) для мобильного приложения «Прогноз отказа станка».
Запуск локально:   python -m uvicorn main:app --reload
Запуск на хостинге: uvicorn main:app --host 0.0.0.0 --port $PORT
"""
import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import features  # noqa: F401  (нужен, чтобы joblib смог загрузить Pipeline с add_features)

BASE = Path(__file__).parent
INFO = json.loads((BASE / "model_info.json").read_text(encoding="utf-8"))
MODEL = joblib.load(BASE / "models" / "RandomForest.joblib")   # Pipeline: признаки + предобработка + Random Forest
THRESHOLD = INFO["threshold"]            # порог решения (выбран по обучающим данным, максимум F1)
ATTENTION = INFO["attention_level"]      # ниже: «норма»; между ATTENTION и THRESHOLD: «внимание»
RANGES = INFO["ranges"]                  # диапазоны признаков в обучающих данных

app = FastAPI(title="Makine Arıza Tahmini API", version="1.0")


class MachineInput(BaseModel):
    """Входные данные. Жёсткие границы отсекают физически невозможные значения (ошибки ввода)."""
    type: Literal["L", "M", "H"]
    air_temp_K: float = Field(ge=280, le=320)
    process_temp_K: float = Field(ge=290, le=330)
    rpm: float = Field(ge=500, le=5000)
    torque_Nm: float = Field(ge=0, le=150)
    tool_wear_min: float = Field(ge=0, le=400)


@app.get("/health")
def health():
    """Проверка, что сервер проснулся (её вызывает приложение при запуске)."""
    return {"status": "ok", "model": "RandomForest"}


@app.get("/api/info")
def info():
    """Метрики модели, диапазоны признаков и примеры для экранов «Модель» и «О проекте»."""
    return INFO


@app.post("/api/predict")
def predict(item: MachineInput):
    row = item.model_dump()
    X = pd.DataFrame([row])
    try:
        p = float(MODEL.predict_proba(X)[0, 1])
    except Exception as e:  # непредвиденная ошибка модели
        raise HTTPException(status_code=500, detail=f"Model error: {e}")

    level = "risk" if p >= THRESHOLD else ("attention" if p >= ATTENTION else "normal")

    # Предупреждения: значение допустимо физически, но вне диапазона обучающих данных
    warnings = []
    for k, r in RANGES.items():
        v = row[k]
        if v < r["min"] or v > r["max"]:
            warnings.append({"field": k, "min": r["min"], "max": r["max"], "value": v})

    return {
        "probability": p,
        "threshold": THRESHOLD,
        "level": level,
        "warnings": warnings,
        "derived": {
            "temp_diff_K": row["process_temp_K"] - row["air_temp_K"],
            "power_W": row["torque_Nm"] * row["rpm"] * 2 * 3.141592653589793 / 60,
        },
    }


# ------------------------------------------------------------ Приложение (PWA)
@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/sw.js")
def service_worker():
    # service worker должен отдаваться из корня, чтобы управлять всем приложением
    return FileResponse(BASE / "static" / "sw.js", media_type="application/javascript",
                        headers={"Cache-Control": "no-cache"})


@app.get("/manifest.webmanifest")
def manifest():
    return FileResponse(BASE / "static" / "manifest.webmanifest", media_type="application/manifest+json")


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
