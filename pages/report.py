import streamlit as st
import numpy as np
import pandas as pd
import math
import json
import cv2
import os
import warnings

# -----------------------------------------------------------------------------
# WARNING SUPPRESSION
# -----------------------------------------------------------------------------
warnings.filterwarnings("ignore", category=UserWarning, module="torch.functional")

# =============================================================================
# 1. ESTILOS MINIMALISTAS (Lila Pastel)
# =============================================================================
def apply_custom_css():
    st.markdown("""
        <style>
        /* Fondo general lila pastel muy suave */
        .stApp {
            background-color: #F8F5FB;
        }
        /* Tarjetas KPI lila pastel */
        div[data-testid="metric-container"] {
            background-color: #EBE4F4;
            border-radius: 12px;
            padding: 15px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.02);
            border: 1px solid #DED4EB;
        }
        /* Tipografía y encabezados */
        h1, h2, h3, h4 {
            color: #4A3E5D;
            font-family: 'Helvetica Neue', sans-serif;
        }
        /* Cajas de alerta y recomendación */
        .info-box {
            background-color: #FFFFFF;
            border-left: 5px solid #A385E0;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 15px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
            height: 100%;
        }
        </style>
    """, unsafe_allow_html=True)

# =============================================================================
# 2. MOTOR MATEMÁTICO Y EXTRACCIÓN VISUAL (Kinematic Calculator)
# =============================================================================
class KinematicCalculator:
    @staticmethod  # <--- CORREGIDO: Sin el "st."
    def calculate_angle(p1, p2, p3):
        """Calcula el ángulo en p2 dados los puntos p1, p2, p3 (coordenadas x,y)"""
        if not p1 or not p2 or not p3: return None
        
        v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
        v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
        
        cosine_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
        return round(angle, 1)
    
    @classmethod
    def extract_joint_timeseries(cls, frames_data, joint_a, joint_b, joint_c):
        """Extrae la onda de ángulos a lo largo del tiempo de una extremidad"""
        angles = []
        for frame in frames_data:
            kps = {kp['id']: (kp['x'], kp['y']) for kp in frame.get('keypoints', [])}
            
            p1 = kps.get(joint_a)
            p2 = kps.get(joint_b)
            p3 = kps.get(joint_c)
            
            angle = cls.calculate_angle(p1, p2, p3)
            if angle: angles.append(angle)
            else: angles.append(np.nan) # Mantener estructura temporal si el punto se oculta
            
        return pd.Series(angles).interpolate() # Suaviza posibles saltos de IA

    @staticmethod
    def extract_critical_frame(video_path, frame_index, frame_data, joint_ids, angle_val, color=(163, 133, 224)):
        """
        Extrae un fotograma específico del archivo de video original, dibuja la 
        articulación implicada y retorna el array RGB listo para Streamlit.
        """
        if not os.path.exists(video_path): 
            return None
        
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        cap.release()
        
        if not ret: 
            return None

        # Reconstruir mapa de keypoints locales del frame solicitado
        kps = {kp['id']: (int(kp['x']), int(kp['y'])) for kp in frame_data.get('keypoints', [])}
        pts = [kps.get(jid) for jid in joint_ids]
        
        if all(pts):
            # Dibujar los vectores segmentarios sobre el frame original
            cv2.line(frame, pts[0], pts[1], color, thickness=4, lineType=cv2.LINE_AA)
            cv2.line(frame, pts[1], pts[2], color, thickness=4, lineType=cv2.LINE_AA)
            
            # Dibujar los nodos articulares
            for pt in pts:
                cv2.circle(frame, pt, radius=7, color=color, thickness=-1, lineType=cv2.LINE_AA)
            
            # Rotular el valor numérico del ángulo junto al nodo del vértice (p2)
            text_org = (pts[1][0] + 20, pts[1][1] - 10)
            cv2.putText(frame, f"{angle_val} deg", text_org, cv2.FONT_HERSHEY_SIMPLEX, 
                        1.1, color, thickness=3, lineType=cv2.LINE_AA)

        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# =============================================================================
# 3. MOTOR DE DIAGNÓSTICO (Diagnostic Engine)
# =============================================================================
class DiagnosticEngine:
    def __init__(self, profile):
        self.profile = profile
        self.goal = profile.get("primary_goal", "")
        self.pain = profile.get("pain_zones", [])
        
    def get_target_knee_extension(self):
        """Ajusta dinámicamente la ventana óptima de extensión de rodilla"""
        min_ext, max_ext = 140, 150 
        
        if "Dolor Anterior de Rodilla (Patelar)" in self.pain:
            min_ext, max_ext = 144, 152 
        elif "Dolor Posterior de Rodilla" in self.pain:
            min_ext, max_ext = 138, 145 
            
        if self.goal == "Optimizar Rendimiento / Eficiencia Aerodinámica":
            min_ext, max_ext = 142, 148 
            
        return min_ext, max_ext

    def generate_recommendation(self, current_max_knee):
        min_ext, max_ext = self.get_target_knee_extension()
        
        if current_max_knee < min_ext:
            diff = round(min_ext - current_max_knee, 1)
            return (f"🚨 **Rodilla Sub-Extendida ({current_max_knee}°).** Estás debajo del rango óptimo ({min_ext}°-{max_ext}°). "
                    f"**Acción:** Eleva el sillín aproximadamente {diff * 2}mm. Esto liberará tensión patelar y mejorará la palanca.")
        elif current_max_knee > max_ext:
            diff = round(current_max_knee - max_ext, 1)
            return (f"🚨 **Rodilla Sobre-Extendida ({current_max_knee}°).** Superas el rango seguro ({min_ext}°-{max_ext}°). "
                    f"**Acción:** Baja el sillín aproximadamente {diff * 2}mm para evitar la rotación pélvica excesiva y proteger la zona lumbar.")
        else:
            return f"✅ **Extensión de Rodilla Óptima ({current_max_knee}°).** Estás dentro de la ventana ideal para tus objetivos clínicos."

# =============================================================================
# 4. CONSTRUCCIÓN DE LA INTERFAZ (UI Build)
# =============================================================================
st.set_page_config(page_title="Kinematic Report", layout="wide")
apply_custom_css()

st.title("🧠 Diagnóstico Clínico Automatizado")
st.markdown("Análisis cruzado de los objetivos del perfil vs. Realidad Cinemática con evidencia fotográfica.")

# Cargar la base de datos de la sesión
registry = st.session_state.get('inference_registry', {})

if not registry or "rider_profile" not in registry:
    st.warning("⚠️ No se encontraron datos en el registro. Por favor, completa el Perfil (Paso 1) y graba la Inferencia (Paso 2) primero.")
    st.stop()

# Inicializamos Motores
profile = registry["rider_profile"]
diagnostico = DiagnosticEngine(profile)

st.markdown("---")
st.subheader("1. Contexto del Atleta")
st.write(f"**Objetivo Primario:** `{profile.get('primary_goal')}` | **Disciplina:** `{profile.get('discipline')}` | **Molestias:** `{', '.join(profile.get('pain_zones', []))}`")

# -----------------------------------------------------------------------------
# LÓGICA DE PERSPECTIVAS Y EXTRACCIÓN VISUAL CRÍTICA
# -----------------------------------------------------------------------------
df_angles = pd.DataFrame()
kpi_data = {}
critical_snapshots = {}

if "Drive Side (Right)" in registry:
    perspective_dict = registry["Drive Side (Right)"]
    data_right = perspective_dict["data"]
    frames = data_right["frames"]
    vid_path = perspective_dict["video_path"] # Ruta al video procesado/original
    
    # Pierna Derecha: Cadera(12) - Rodilla(14) - Tobillo(16)
    r_knee_series = KinematicCalculator.extract_joint_timeseries(frames, 12, 14, 16)
    # Tronco/Cadera Derecha: Hombro(6) - Cadera(12) - Rodilla(14)
    r_hip_series = KinematicCalculator.extract_joint_timeseries(frames, 6, 12, 14)
    
    df_angles["Rodilla Derecha"] = r_knee_series
    
    max_knee_val = r_knee_series.max()
    min_hip_val = r_hip_series.min()
    kpi_data["max_ext_r_knee"] = max_knee_val
    kpi_data["min_flex_r_hip"] = min_hip_val

    # --- EXTRACCIÓN DE IMAGEN: MOMENTO BDC (Máxima Extensión Rodilla) ---
    idx_max_knee = r_knee_series.idxmax()
    frame_max_knee = frames[idx_max_knee]
    img_bdc = KinematicCalculator.extract_critical_frame(
        vid_path, frame_max_knee["frame_index"], frame_max_knee,
        joint_ids=[12, 14, 16], angle_val=max_knee_val, color=(163, 133, 224) # Lila Principal
    )
    if img_bdc is not None:
        critical_snapshots["BDC_Right"] = img_bdc

    # --- EXTRACCIÓN DE IMAGEN: MOMENTO TDC (Máxima Compresión Cadera) ---
    idx_min_hip = r_hip_series.idxmin()
    frame_min_hip = frames[idx_min_hip]
    img_tdc = KinematicCalculator.extract_critical_frame(
        vid_path, frame_min_hip["frame_index"], frame_min_hip,
        joint_ids=[6, 12, 14], angle_val=min_hip_val, color=(140, 105, 200) # Lila Oscuro para contraste
    )
    if img_tdc is not None:
        critical_snapshots["TDC_Right"] = img_tdc

if "Non-Drive Side (Left)" in registry:
    perspective_dict_left = registry["Non-Drive Side (Left)"]
    frames_left = perspective_dict_left["data"]["frames"]
    # Pierna Izquierda: Cadera(11) - Rodilla(13) - Tobillo(15)
    l_knee_series = KinematicCalculator.extract_joint_timeseries(frames_left, 11, 13, 15)
    df_angles["Rodilla Izquierda"] = l_knee_series
    kpi_data["max_ext_l_knee"] = l_knee_series.max()

# =============================================================================
# RENDERIZADO DE LA INTERFAZ BIOMECÁNICA
# =============================================================================

# -----------------------------------------------------------------------------
# TABLA DE CONTROLES E INFORME (KPIs)
# -----------------------------------------------------------------------------
st.markdown("---")
st.subheader("2. Biomecánica Articular (Puntos Muertos)")

col1, col2, col3 = st.columns(3)
with col1:
    val = kpi_data.get("max_ext_r_knee", 0)
    st.metric(label="Máx Extensión Rodilla (Der)", value=f"{val:.1f}°", help="Medido en el Punto Muerto Inferior (BDC)")
with col2:
    val_l = kpi_data.get("max_ext_l_knee", "N/A")
    if val_l != "N/A": val_l = f"{val_l:.1f}°"
    st.metric(label="Máx Extensión Rodilla (Izq)", value=val_l, help="Requiele video del lado izquierdo")
with col3:
    val_hip = kpi_data.get("min_flex_r_hip", 0)
    st.metric(label="Cierre de Cadera Máximo", value=f"{val_hip:.1f}°", help="Medido en el Punto Muerto Superior (TDC).")

# -----------------------------------------------------------------------------
# SISTEMA DE PRESCRIPCIÓN AUTOMATIZADA CON EVIDENCIA EN IMAGEN
# -----------------------------------------------------------------------------
st.markdown("---")
st.subheader("3. Prescripción, Ajustes y Evidencia del Análisis")

# Bloque A: Sillín (Rodilla en BDC)
if "max_ext_r_knee" in kpi_data:
    target_min, target_max = diagnostico.get_target_knee_extension()
    recomendacion = diagnostico.generate_recommendation(kpi_data["max_ext_r_knee"])
    
    col_text, col_img = st.columns([1, 1])
    with col_text:
        st.markdown(f"""
        <div class="info-box">
            <h4>Ajuste de Altura de Sillín</h4>
            <p><b>Ventana Óptima Personalizada:</b> {target_min}° - {target_max}° <i>(Mapeado por historial clínico)</i></p>
            <p>{recomendacion}</p>
        </div>
        """, unsafe_allow_html=True)
    with col_img:
        if "BDC_Right" in critical_snapshots:
            st.image(critical_snapshots["BDC_Right"], 
                     caption=f"Evidencia Fotográfica BDC - Extensión máxima de rodilla medida a {kpi_data['max_ext_r_knee']}°", 
                     width=None)

    st.markdown("<br>", unsafe_allow_html=True)

# Bloque B: Tren Delantero (Cadera en TDC)
if "min_flex_r_hip" in kpi_data:
    val_hip = kpi_data["min_flex_r_hip"]
    if val_hip < 45:
        txt = "🚨 **Bloqueo Pélvico Detectado.** El ángulo de la cadera es extremadamente cerrado en la parte alta de la pedalada. Esto compromete la ergonomía respiratoria y puede generar pinzamiento acetabular. **Acción:** Eleva el manillar añadiendo espaciadores bajo la potencia o reduce la longitud de las bielas."
    else:
        txt = "✅ **Movilidad de Cadera Libre.** El ángulo superior de la cadera permite el paso correcto del fémur durante el TDC sin generar compensaciones lumbares peligrosas."
        
    col_text_hip, col_img_hip = st.columns([1, 1])
    with col_text_hip:
        st.markdown(f"""
        <div class="info-box">
            <h4>Ajuste del Tren Delantero (Manillar/Stack)</h4>
            <p><b>Límite Crítico Funcional:</b> > 45.0°</p>
            <p>{txt}</p>
        </div>
        """, unsafe_allow_html=True)
    with col_img_hip:
        if "TDC_Right" in critical_snapshots:
            st.image(critical_snapshots["TDC_Right"], 
                     caption=f"Evidencia Fotográfica TDC - Máxima compresión fémoro-lumbar medida a {val_hip}°", 
                     width=None)

# -----------------------------------------------------------------------------
# ONDA SENOIDAL (Gráfico de Líneas)
# -----------------------------------------------------------------------------
st.markdown("---")
st.subheader("4. Oscilación de la Pedalada (Firma Cinemática)")
if not df_angles.empty:
    st.write("La curva representa la flexión y extensión fluida de la rodilla frame a frame. Picos altos son el BDC (pedal abajo), valles son el TDC (pedal arriba).")
    st.line_chart(df_angles, height=350, use_container_width=True)
else:
    st.info("No hay datos de video lateral para graficar la oscilación.")