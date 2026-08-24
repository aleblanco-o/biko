import streamlit as st
import json

# -----------------------------------------------------------------------------
# CONFIGURACIÓN DE PÁGINA
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Rider Profile & Metrics", layout="wide")

st.title("Step 1: Centralized Rider Profile & Medical Intake")
st.write("Estructuración de datos antropométricos y sintomatología clínica para la consolidación del reporte cinemático.")
st.markdown("---")

# -----------------------------------------------------------------------------
# INICIALIZACIÓN DEL REGISTRO CENTRALIZADO
# -----------------------------------------------------------------------------
# Aseguramos que la base de datos temporal comparta el mismo contenedor de las poses
if 'inference_registry' not in st.session_state:
    st.session_state['inference_registry'] = {}

# Cargar valores preexistentes si el usuario regresa a esta pestaña para editar
saved_profile = st.session_state['inference_registry'].get("rider_profile", {})

# -----------------------------------------------------------------------------
# CAPTURA DE DATOS EXPANDIDA
# -----------------------------------------------------------------------------
col_left, col_right = st.columns(2)

with col_left:
    st.header("1. Datos Antropométricos Base")
    age = st.number_input("Edad", min_value=10, max_value=100, value=int(saved_profile.get("age", 30)), step=1)
    gender = st.selectbox("Género Biológico", ["Masculino", "Femenino", "No definido"], 
                          index=["Masculino", "Femenino", "No definido"].index(saved_profile.get("gender", "Masculino")))
    
    height_cm = st.number_input("Altura Total (cm)", min_value=100, max_value=230, value=int(saved_profile.get("height_cm", 175)), step=1)
    weight_kg = st.number_input("Peso Corporal (kg)", min_value=30, max_value=150, value=int(saved_profile.get("weight_kg", 70)), step=1)
    
    # --- MÉTRICAS BIOMECÁNICAS AMPLIADAS ---
    st.markdown("##### Dimensiones Segmentarias Relevantes")
    inseam_cm = st.number_input(
        "Longitud de Entrepierna (cm)", 
        min_value=50, max_value=120, value=int(saved_profile.get("inseam_cm", 80)), step=1,
        help="Métrica crucial para el cálculo matemático predictivo de la altura del sillín."
    )
    torso_cm = st.number_input(
        "Longitud del Torso (cm)", 
        min_value=40, max_value=100, value=int(saved_profile.get("torso_cm", 60)), step=1,
        help="Medida desde la cabeza del fémur hasta la horquilla esternal. Define el alcance del cuadro."
    )

with col_right:
    st.header("2. Disciplina, Experiencia y Material")
    discipline = st.selectbox(
        "Modalidad de Ciclismo Primaria",
        ["Ruta", "Gravel", "MTB (Cross Country/Trail)", "Triatlón / Contrarreloj (TT)", "Urbano / Commuting"],
        index=["Ruta", "Gravel", "MTB (Cross Country/Trail)", "Triatlón / Contrarreloj (TT)", "Urbano / Commuting"].index(saved_profile.get("discipline", "Ruta"))
    )
    
    experience = st.selectbox(
        "Nivel de Experiencia / Competencia",
        ["Principiante (< 1 año)", "Recreacional / Intermedio", "Competitivo / Elite"],
        index=["Principiante (< 1 año)", "Recreacional / Intermedio", "Competitivo / Elite"].index(saved_profile.get("experience", "Recreacional / Intermedio"))
    )
    
    hours_per_week = st.select_slider(
        "Volumen de Entrenamiento Promedio (Horas/Semana)",
        options=["Menos de 2h", "2 a 5h", "5 a 10h", "Más de 10h"],
        value=saved_profile.get("hours_per_week", "2 a 5h")
    )
    
    pedal_type = st.selectbox(
        "Interfaz Zapatilla-Pedal (Cleats)",
        ["Pedal de Plataforma (Sin calas)", "Cala de Montaña (SPD / 2 tornillos)", "Cala de Ruta (SPD-SL / Look / 3 tornillos)"],
        index=["Pedal de Plataforma (Sin calas)", "Cala de Montaña (SPD / 2 tornillos)", "Cala de Ruta (SPD-SL / Look / 3 tornillos)"].index(saved_profile.get("pedal_type", "Pedal de Plataforma (Sin calas)"))
    )

st.markdown("---")
st.header("3. Perfil de Sintomatología y Objetivos Clínicos")

col_pain1, col_pain2 = st.columns(2)

with col_pain1:
    # --- MAPEO CLÍNICO DE DOLOR AMPLIADO ---
    pain_zones = st.multiselect(
        "Zonas de disconfort o dolor activo durante/después de rodar:",
        ["Ninguno", "Dolor Anterior de Rodilla (Patelar)", "Dolor Posterior de Rodilla", "Sobrecarga Lumbar (Espalda Baja)", 
         "Tensión Cervical (Cuello/Hombros)", "Adormecimiento Genital / Perineal", "Pies Calientes / Adormecimiento de Ortejos", "Hormigueo en Manos/Muñecas"],
        default=saved_profile.get("pain_zones", ["Ninguno"])
    )

with col_pain2:
    primary_goal = st.selectbox(
        "Objetivo Principal del Ajuste Biomecánico",
        [
            "Selecciona un objetivo...",
            "Incrementar Confort / Mitigar Dolor Crónico",
            "Optimizar Rendimiento / Eficiencia Aerodinámica",
            "Prevención de Lesiones",
            "Sostenibilidad de Postura en Larga Distancia"
        ],
        index=[
            "Selecciona un objetivo...",
            "Incrementar Confort / Mitigar Dolor Crónico",
            "Optimizar Rendimiento / Eficiencia Aerodinámica",
            "Prevención de Lesiones",
            "Sostenibilidad de Postura en Larga Distancia"
        ].index(saved_profile.get("primary_goal", "Selecciona un objetivo..."))
    )

# -----------------------------------------------------------------------------
# SISTEMA DE GUARDADO CENTRALIZADO Y UNIFICADO
# -----------------------------------------------------------------------------
st.markdown("---")

# Contenedor dinámico para previsualizar el estado del JSON global
with st.expander("📊 Depuración: Estado actual del JSON Maestro (Inference Registry)"):
    st.json(st.session_state['inference_registry'])

if st.button("Guardar Perfil en Registro Central", type="primary"):
    if primary_goal == "Selecciona un objective...":
        st.error("Error: Es obligatorio seleccionar un objetivo principal para estructurar los algoritmos del reporte.")
    else:
        # Empaquetamos todo en un sub-diccionario dedicado dentro del registro general
        st.session_state['inference_registry']["rider_profile"] = {
            "age": age,
            "gender": gender,
            "height_cm": height_cm,
            "weight_kg": weight_kg,
            "inseam_cm": inseam_cm,
            "torso_cm": torso_cm,
            "discipline": discipline,
            "experience": experience,
            "hours_per_week": hours_per_week,
            "pedal_type": pedal_type,
            "pain_zones": pain_zones,
            "primary_goal": primary_goal
        }
        st.success("✅ Perfil guardado con éxito dentro del archivo maestro. Los datos ya están listos para ser vinculados con la captura de video y generar tu reporte.")
        st.rerun()