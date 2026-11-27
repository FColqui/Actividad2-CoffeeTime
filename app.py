import joblib
import pandas as pd
import streamlit as st

# Configuración de la página
st.set_page_config(
    page_title="CoffeeTime Café | Predicción de regreso",
    page_icon="☕",
    layout="centered",
)

MODEL_PATH = "model.joblib"

# Orden EXACTO de columnas usado durante el entrenamiento
NUMERIC_COLS = [
    "edad",
    "visitas_ultimos_90_dias",
    "gasto_promedio",
    "dias_desde_ultima_visita",
    "usa_programa_fidelidad",
    "descuentos_utilizados",
    "calificacion_promedio",
    "frecuencia_compras",
]

CATEGORICAL_COLS = [
    "canal_compra",
    "producto_favorito",
]

FEATURE_ORDER = NUMERIC_COLS + CATEGORICAL_COLS

CANALES = ["Presencial", "Aplicación", "Delivery"]
PRODUCTOS = ["Postres", "Bebidas frías", "Café", "Otros"]


@st.cache_resource(show_spinner="Cargando modelo...")
def load_model(path):
    return joblib.load(path)


try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"No se encontró {MODEL_PATH}. "
        "Colócalo en la misma carpeta que app.py."
    )
    st.stop()
except Exception as e:
    st.error(f"Error al cargar el modelo: {e}")
    st.stop()


st.title("☕ CoffeeTime Café")
st.subheader("Predicción de regreso de clientes")
st.caption(
    "Ingrese los datos del cliente para estimar la probabilidad de regreso en los próximos 30 días."
)

st.divider()

with st.form("form_prediccion"):

    st.markdown("### Datos del cliente")

    col1, col2 = st.columns(2)

    with col1:
        edad = st.number_input(
            "Edad",
            min_value=18,
            max_value=65,
            value=35,
            step=1,
        )

        visitas = st.number_input(
            "Visitas últimos 90 días",
            min_value=0,
            value=5,
            step=1,
        )

        gasto_promedio = st.number_input(
            "Gasto promedio",
            min_value=0.0,
            value=22.0,
            step=0.5,
        )

        dias_ultima = st.number_input(
            "Días desde última visita",
            min_value=0,
            value=15,
            step=1,
        )

        fidelidad = st.selectbox(
            "Programa de fidelidad",
            ["Sí", "No"],
        )

    with col2:
        descuentos = st.number_input(
            "Descuentos utilizados",
            min_value=0,
            value=1,
            step=1,
        )

        calificacion = st.slider(
            "Calificación promedio",
            min_value=0.0,
            max_value=5.0,
            value=4.1,
            step=0.1,
        )

        frecuencia = st.number_input(
            "Frecuencia de compras",
            min_value=0.0,
            value=1.7,
            step=0.1,
        )

        canal = st.selectbox(
            "Canal de compra",
            CANALES,
        )

        producto = st.selectbox(
            "Producto favorito",
            PRODUCTOS,
        )

    submitted = st.form_submit_button(
        "Predecir",
        use_container_width=True,
    )

if submitted:

    datos = {
        "edad": edad,
        "visitas_ultimos_90_dias": visitas,
        "gasto_promedio": gasto_promedio,
        "dias_desde_ultima_visita": dias_ultima,
        "usa_programa_fidelidad": 1 if fidelidad == "Sí" else 0,
        "descuentos_utilizados": descuentos,
        "calificacion_promedio": calificacion,
        "frecuencia_compras": frecuencia,
        "canal_compra": canal,
        "producto_favorito": producto,
    }

    input_df = pd.DataFrame([datos])[FEATURE_ORDER]

    try:
        prob = model.predict_proba(input_df)[0]

        prob_no_regresa = float(prob[0])
        prob_regresa = float(prob[1])

        st.divider()
        st.markdown("### Resultado")

        if prob_regresa >= 0.5:
            st.success("✅ El cliente probablemente regresará en 30 días")
        else:
            st.error("❌ El cliente probablemente NO regresará en 30 días")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Probabilidad de regreso",
                f"{prob_regresa:.1%}"
            )

        with col2:
            st.metric(
                "Probabilidad de no regreso",
                f"{prob_no_regresa:.1%}"
            )

        st.progress(prob_regresa)

        with st.expander("Ver datos enviados al modelo"):
            st.dataframe(
                input_df,
                use_container_width=True,
                hide_index=True,
            )

    except Exception as e:
        st.error(f"Error durante la predicción: {e}")

st.divider()
st.caption(
    "CoffeeTime Café · Random Forest Classifier"
)
