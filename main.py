import json
import logging
import os
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI, Query
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("coffee")
BASE = Path(__file__).parent

NUM = [
    "edad",
    "visitas_ultimos_90_dias",
    "gasto_promedio",
    "dias_desde_ultima_visita",
    "usa_programa_fidelidad",
    "descuentos_utilizados",
    "calificacion_promedio",
    "frecuencia_compras",
]
CAT = ["canal_compra", "producto_favorito"]
CATEGORIAS = {
    "canal_compra": ["Presencial", "Aplicación", "Delivery"],
    "producto_favorito": ["Postres", "Bebidas frías", "Café", "Otros"],
}


def cargar_modelo():
    """Carga model.joblib y verifica que coincida con model_meta.json y con este código."""
    meta = json.loads((BASE / "model_meta.json").read_text(encoding="utf-8"))

    if meta["columnas"]["numericas"] != NUM or meta["columnas"]["categoricas"] != CAT:
        raise RuntimeError(
            "Las columnas del modelo no coinciden con main.py. Reentrena con train.py."
        )
    if meta["categorias"] != CATEGORIAS:
        raise RuntimeError(
            "Las categorías del modelo no coinciden con main.py. Reentrena con train.py."
        )

    v_train = meta["versiones"]["scikit-learn"]
    if v_train != sklearn.__version__:
        msg = (
            f"scikit-learn {sklearn.__version__} en ejecución != {v_train} usada al entrenar. "
            "Reentrena con train.py o fija la versión en requirements.txt."
        )
        if os.getenv("STRICT_VERSIONS") == "1":
            raise RuntimeError(msg)
        log.warning(msg)

    modelo = joblib.load(BASE / "model.joblib")
    if [int(c) for c in modelo.classes_] != [0, 1]:
        raise RuntimeError(f"Clases inesperadas en el modelo: {list(modelo.classes_)}")

    umbral = float(os.getenv("UMBRAL_DEFAULT") or meta["umbral_default"])
    if not 0 <= umbral <= 1:
        raise RuntimeError("UMBRAL_DEFAULT debe estar entre 0 y 1.")
    return modelo, meta, umbral


model, META, UMBRAL = cargar_modelo()

app = FastAPI(title="Coffee Data Product")

# CORS: el HTML se sirve desde este mismo origen, así que no lo necesita.
# Solo hace falta para consumir /predict desde otro origen. Define CORS_ORIGINS con
# orígenes separados por coma (ej. "https://mi-frontend.com"); por defecto "*" (cualquiera).
CORS_ORIGINS = [
    o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class Cliente(BaseModel):
    edad: int = Field(ge=18, le=65)
    visitas_ultimos_90_dias: int = Field(ge=0)
    gasto_promedio: float = Field(ge=0)
    dias_desde_ultima_visita: int = Field(ge=0)
    canal_compra: Literal["Presencial", "Aplicación", "Delivery"]
    producto_favorito: Literal["Postres", "Bebidas frías", "Café", "Otros"]
    usa_programa_fidelidad: Literal[0, 1]
    descuentos_utilizados: int = Field(ge=0)
    calificacion_promedio: float = Field(ge=0, le=5)
    frecuencia_compras: float = Field(ge=0)


def _mensaje(err: dict) -> str:
    t, ctx = err["type"], err.get("ctx", {})
    if t == "missing":
        return "es obligatorio"
    if t == "greater_than_equal":
        return f"debe ser mayor o igual a {ctx['ge']}"
    if t == "less_than_equal":
        return f"debe ser menor o igual a {ctx['le']}"
    if t == "literal_error":
        return f"valor no permitido (opciones: {ctx['expected']})"
    if t == "int_from_float":
        return "debe ser un número entero"
    if t in ("int_parsing", "int_type", "float_parsing", "float_type"):
        return "debe ser un número válido"
    if t == "json_invalid":
        return "el cuerpo de la solicitud no es un JSON válido"
    return "valor inválido"


@app.exception_handler(RequestValidationError)
async def validacion(_, exc: RequestValidationError):
    errores = [
        {
            "campo": (
                str(e["loc"][-1])
                if len(e["loc"]) > 1 and e["type"] != "json_invalid"
                else "solicitud"
            ),
            "mensaje": _mensaje(e),
        }
        for e in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"errores": errores})


@app.get("/")
def index():
    return FileResponse(BASE / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "entrenado_en_utc": META["entrenado_en_utc"],
        "umbral_default": UMBRAL,
    }


@app.get("/meta")
def meta():
    return META


@app.post("/predict")
def predict(c: Cliente, umbral: Optional[float] = Query(None, ge=0, le=1)):
    """umbral (query, opcional): clase 1 si P(regresa) >= umbral. Si se omite, usa el del servidor."""
    u = UMBRAL if umbral is None else umbral
    X = pd.DataFrame([c.model_dump()], columns=NUM + CAT)
    p1 = float(model.predict_proba(X)[0][1])
    clase = int(p1 >= u)
    return {
        "prediccion": clase,
        "etiqueta": "Regresa en 30 días" if clase else "No regresa en 30 días",
        "probabilidad_regreso": round(p1, 4),
        "probabilidad_no_regreso": round(1 - p1, 4),
        "umbral_usado": u,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)