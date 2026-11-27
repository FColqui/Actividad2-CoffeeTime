import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).parent
CSV = BASE / "clientes_historicos.csv"
MODEL_PATH = BASE / "model.joblib"
META_PATH = BASE / "model_meta.json"

TARGET = "regresa_30_dias"
EXCLUIDAS = ["cliente_id"]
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
UMBRAL_DEFAULT = 0.5
UMBRALES_EVALUADOS = [0.3, 0.4, 0.5, 0.6, 0.7]
SEED = 42


def validar_dataset(df: pd.DataFrame) -> None:
    requeridas = set(NUM + CAT + [TARGET])
    faltantes = sorted(requeridas - set(df.columns))
    if faltantes:
        raise ValueError(f"Faltan columnas requeridas en el CSV: {faltantes}")

    nulos = df[NUM + CAT + [TARGET]].isna().sum()
    nulos_nonzero = nulos[nulos > 0].to_dict()
    if nulos_nonzero:
        raise ValueError(f"Se encontraron valores nulos/faltantes: {nulos_nonzero}")

    clases_unicas = sorted(df[TARGET].unique().tolist())
    if clases_unicas != [0, 1]:
        raise ValueError(f"Columna objetivo inválida ({TARGET}): se esperaba [0, 1], se obtuvo {clases_unicas}")


def construir_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUM),
            (
                "cat",
                OneHotEncoder(
                    categories=[CATEGORIAS[c] for c in CAT],
                    handle_unknown="ignore",
                ),
                CAT,
            ),
        ]
    )
    return Pipeline(
        [
            ("pre", pre),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def metricas(y_true, proba, umbral):
    pred = (proba >= umbral).astype(int)
    return {
        "umbral": umbral,
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
    }


def main() -> None:
    df = pd.read_csv(CSV, encoding="utf-8-sig")
    validar_dataset(df)

    cols_a_dropear = [c for c in EXCLUIDAS if c in df.columns]
    df_limpio = df.drop(columns=cols_a_dropear) if cols_a_dropear else df

    X = df_limpio[NUM + CAT]
    y = df_limpio[TARGET].astype(int)

    # 1. Validación cruzada estratificada sobre el dataset completo
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_validate(
        construir_pipeline(),
        X,
        y,
        cv=cv,
        scoring={"f1": "f1", "roc_auc": "roc_auc", "accuracy": "accuracy"},
        n_jobs=-1,
    )
    resumen_cv = {
        metrica: {
            "media": round(float(np.mean(valores)), 4),
            "std": round(float(np.std(valores)), 4),
        }
        for metrica, valores in (
            ("f1", cv_scores["test_f1"]),
            ("roc_auc", cv_scores["test_roc_auc"]),
            ("accuracy", cv_scores["test_accuracy"]),
        )
    }

    # 2. Split 80/20 para métricas de prueba
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    modelo_eval = construir_pipeline()
    modelo_eval.fit(X_tr, y_tr)

    proba = modelo_eval.predict_proba(X_te)[:, 1]
    m_prueba = {
        **metricas(y_te, proba, UMBRAL_DEFAULT),
        "roc_auc": round(float(roc_auc_score(y_te, proba)), 4),
    }
    print(json.dumps({"cv_5folds": resumen_cv, "holdout_80_20": m_prueba}, indent=2))

    # 3. Entrenamiento final en 100% de datos para despliegue
    modelo_prod = construir_pipeline()
    modelo_prod.fit(X, y)
    joblib.dump(modelo_prod, MODEL_PATH)

    meta = {
        "entrenado_en_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "archivo": CSV.name,
            "filas": int(len(df_limpio)),
            "filas_train": int(len(X_tr)),
            "filas_prueba": int(len(X_te)),
            "random_state": SEED,
        },
        "columnas": {
            "numericas": NUM,
            "categoricas": CAT,
            "objetivo": TARGET,
            "excluidas": EXCLUIDAS,
        },
        "categorias": CATEGORIAS,
        "clases": [int(c) for c in modelo_prod.classes_],
        "umbral_default": UMBRAL_DEFAULT,
        "metricas_cv_5folds": resumen_cv,
        "metricas_prueba": m_prueba,
        "metricas_por_umbral": [metricas(y_te, proba, u) for u in UMBRALES_EVALUADOS],
        "nota_metricas": (
            "Las métricas de prueba y por umbral corresponden al split 80/20; "
            "metricas_cv_5folds resume validación cruzada estratificada; "
            "el model.joblib guardado se reentrenó con el 100% del dataset."
        ),
        "versiones": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }
    META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Guardados: {MODEL_PATH.name}, {META_PATH.name}")


if __name__ == "__main__":
    main()