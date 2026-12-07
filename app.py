import streamlit as st
from src.pipeline import (
    agente_alerta_vial,
    cargar_modelo,
    entrenar_modelo,
    preparar_datos,
    predecir_riesgo,
    recuperar_normativa,
)

st.set_page_config(
    page_title="Alertas de Velocidad y Riesgo Vial (Colombia)",
    layout="wide",
)
st.title("Sistema de Alertas de Velocidad y Riesgo Vial (Colombia)")


@st.cache_resource
def inicializar_sistema():
    df = preparar_datos()
    cargar_modelo()
    return df


df_datos = inicializar_sistema()

tab1, tab2, tab3 = st.tabs([
    "Simulador y Alerta de Riesgo",
    "Consulta Normativa (RAG)",
    "Métricas y Datos",
])

with tab1:
    st.subheader("Evaluación de Riesgo en Tiempo Real")
    col1, col2, col3 = st.columns(3)
    with col1:
        tramo = st.text_input("Tramo vial", value="TRAMO-01")
        velocidad = st.number_input("Velocidad registrada (km/h)", min_value=1.0, max_value=200.0, value=65.0, step=1.0)
        reincidencia = st.number_input("Reincidencia del conductor/vehículo", min_value=0, max_value=20, value=0, step=1)
    with col2:
        zona = st.selectbox("Zona vial", ["zona_escolar", "residencial", "urbana_general", "corredor_vial"])
        tipo_vehiculo = st.selectbox("Tipo de vehículo", ["automovil", "motocicleta", "camion_bus"])
    with col3:
        clima = st.selectbox("Condición climática", ["seco", "lluvia", "neblina"])
        franja_horaria = st.selectbox("Franja horaria", ["manana", "mediodia", "tarde", "noche"])

    if st.button("Evaluar riesgo"):
        resultado = predecir_riesgo(
            tramo=tramo,
            zona=zona,
            tipo_vehiculo=tipo_vehiculo,
            clima=clima,
            franja_horaria=franja_horaria,
            reincidencia=int(reincidencia),
            velocidad_kmh=float(velocidad),
        )
        alerta = agente_alerta_vial(resultado)

        st.metric("Exceso de velocidad", f"{resultado['exceso_kmh']:+.1f} km/h")
        if resultado["nivel_riesgo"] == "Critico":
            st.error(alerta["resumen_incidente"])
        elif resultado["nivel_riesgo"] == "Medio":
            st.warning(alerta["resumen_incidente"])
        else:
            st.success(alerta["resumen_incidente"])

        st.write("**Acción recomendada:**", alerta["accion_recomendada"])
        st.write("**Probabilidades del modelo:**", resultado["probabilidades"])
        st.write("**Fundamento normativo (RAG):**")
        for frag in alerta["fundamento_rag"]:
            st.markdown(f"- {frag}")

with tab2:
    st.subheader("Consulta de Normativa Vial en Colombia")
    pregunta = st.text_input(
        "Escribe tu consulta sobre límites de velocidad o Ley 2251 de 2022",
        placeholder="Ej. Cuál es el límite de velocidad en zonas escolares y residenciales?",
    )
    if st.button("Consultar normativa") and pregunta.strip():
        resultados = recuperar_normativa(pregunta, top_k=3)
        for idx, item in enumerate(resultados, start=1):
            st.markdown(f"**Fragmento {idx}:** {item}")

with tab3:
    st.subheader("Métricas del Modelo y Muestra de Datos")
    if st.button("Reentrenar modelo y ver métricas"):
        metricas = entrenar_modelo()
        st.write("**Accuracy:**", metricas["accuracy"], "| **F1 Macro:**", metricas["f1_macro"])
        st.text(metricas["reporte"])
    st.dataframe(df_datos.head(20), use_container_width=True)