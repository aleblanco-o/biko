import streamlit as st
import cv2
import numpy as np
import json
import warnings
import os
from mmpose.apis import MMPoseInferencer

# -----------------------------------------------------------------------------
# WARNING SUPPRESSION
# -----------------------------------------------------------------------------
warnings.filterwarnings("ignore", category=UserWarning, module="torch.functional")

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Unified Kinematic Analysis", layout="wide")

st.title("Centralized Kinematic Analysis & Data Consolidation")
st.write("GPU-accelerated pose estimation with unified multi-perspective and profile serialization.")
st.markdown("---")

# -----------------------------------------------------------------------------
# ANATOMICAL DICTIONARIES & PERSPECTIVE FILTERS
# -----------------------------------------------------------------------------
ANATOMY_LABELS = {
    0: "Nose", 1: "L_Eye", 2: "R_Eye", 3: "L_Ear", 4: "R_Ear",
    5: "L_Shoulder", 6: "R_Shoulder", 7: "L_Elbow", 8: "R_Elbow",
    9: "L_Wrist", 10: "R_Wrist", 11: "L_Hip", 12: "R_Hip",
    13: "L_Knee", 14: "R_Knee", 15: "L_Ankle", 16: "R_Ankle"
}

PERSPECTIVE_KEYPOINTS = {
    "Drive Side (Right)": [0, 2, 4, 6, 8, 10, 12, 14, 16],
    "Non-Drive Side (Left)": [0, 1, 3, 5, 7, 9, 11, 13, 15],
    "Front": list(range(17)), 
    "Rear": [5, 6, 11, 12, 13, 14, 15, 16], 
    "Top": [0, 5, 6, 11, 12] 
}

# -----------------------------------------------------------------------------
# RESOURCE INITIALIZATION
# -----------------------------------------------------------------------------
@st.cache_resource
def load_pose_model():
    return MMPoseInferencer(
        pose2d='rtmpose-m_8xb256-420e_coco-256x192', 
        device='cuda:0'  # Explicit GPU declaration
    )

inferencer = load_pose_model()

# Container global compartido con la página de objetivos/perfil
if 'inference_registry' not in st.session_state:
    st.session_state['inference_registry'] = {}

# -----------------------------------------------------------------------------
# USER INTERFACE & ROUTING
# -----------------------------------------------------------------------------
video_paths = {
    "Drive Side (Right)": "videos/drive_side_(right).mp4",
    "Non-Drive Side (Left)": "videos/a.mp4",
    "Front": "videos/front.mp4",
    "Rear": "videos/rear.mp4",
    "Top": "videos/top.mp4"
}

col_controls, col_video = st.columns([3, 7])

with col_controls:
    st.subheader("Inference Parameters")
    selected_angle = st.selectbox("Select Camera Perspective:", list(video_paths.keys()))
    video_path = video_paths[selected_angle]
    
    st.info(f"Target Video Path: `{video_path}`\n\n**Mode:** Full Frame (No Skip)\n**Perspective Filter:** Active\n**Render:** Max Resolution")
    
    execute_and_save = st.button("Run Inference & Save Data", type="primary", use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 📊 Master Data Export")
    st.write("Exporta el archivo unificado que combina el perfil del ciclista y las métricas de video capturadas.")
    
    # Comprobar qué datos tenemos acumulados en la sesión global
    has_profile = "rider_profile" in st.session_state['inference_registry']
    processed_angles = [k for k in st.session_state['inference_registry'].keys() if k != "rider_profile"]
    
    # Mostrar métricas del estado actual del JSON maestro
    st.markdown("**Estado del Reporte:**")
    st.write(f"- 👤 Perfil del Ciclista: {'✅ Vinculado' if has_profile else '❌ Ausente'}")
    st.write(f"- 🎥 Ángulos Procesados: `{len(processed_angles)} / {len(video_paths)}`")
    
    if len(st.session_state['inference_registry']) > 0:
        # Serializamos TODO el diccionario maestro para guardar un solo JSON absoluto
        json_master_data = json.dumps(st.session_state['inference_registry'], indent=4)
        
        st.download_button(
            label="💾 Download Complete Session JSON",
            data=json_master_data,
            file_name="master_bikefit_session_report.json",
            mime="application/json",
            use_container_width=True
        )
    else:
        st.warning("No session data accumulated yet. Run inference or complete the profile step.")

with col_video:
    # 1. Video Player Logic (Muestra el video original o el procesado en bucle nativo)
    if selected_angle in st.session_state['inference_registry']:
        registry_entry = st.session_state['inference_registry'][selected_angle]
        processed_video_path = registry_entry.get("video_path", None)
        
        if processed_video_path and os.path.exists(processed_video_path):
            st.video(processed_video_path, loop=True, autoplay=True, muted=True)
        else:
            if os.path.exists(video_path):
                st.video(video_path) 
    else:
        if os.path.exists(video_path):
            st.video(video_path)
        else:
            st.warning(f"Video file not found at: `{video_path}`. Please verify your directory structure.")

    # UI placeholders para el proceso de cálculo por GPU
    progress_bar = st.empty()
    status_text = st.empty()
    frame_placeholder = st.empty()

# -----------------------------------------------------------------------------
# AUTOMATED INFERENCE EXECUTION
# -----------------------------------------------------------------------------
if execute_and_save:
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        st.error(f"System Error: Cannot locate video file at '{video_path}'.")
    else:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        h_orig = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        w_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        
        processed_filename = f"videos/processed_{selected_angle.replace(' ', '_').lower()}.mp4"
        
        # Codificación nativa web H.264 para evitar reproductores en negro
        fourcc = cv2.VideoWriter_fourcc(*'avc1') 
        out_video = cv2.VideoWriter(processed_filename, fourcc, original_fps, (w_orig, h_orig))

        skeleton_links = [
            (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), 
            (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), 
            (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)
        ]

        allowed_keypoints = PERSPECTIVE_KEYPOINTS.get(selected_angle, list(range(17)))

        perspective_data = {
            "perspective": selected_angle,
            "source_file": video_path,
            "original_fps": original_fps,
            "frames": []
        }
        
        current_frame_idx = 0
        progress_bar_widget = progress_bar.progress(0)
        
        with st.spinner("Processing full-resolution inference via GPU..."):
            while cap.isOpened():
                ret, original_frame = cap.read()
                if not ret:
                    break 
                
                progress_pct = min(current_frame_idx / total_frames, 1.0)
                progress_bar_widget.progress(progress_pct)
                status_text.text(f"Processing Frame: {current_frame_idx} / {total_frames}")
                
                # --- DUAL RESOLUTION LOGIC (Min 720p para aceleración de red) ---
                target_height = 720.0
                if h_orig > target_height:
                    scale_factor = target_height / h_orig
                    w_inf = int(w_orig * scale_factor)
                    h_inf = int(target_height)
                    inference_frame = cv2.resize(original_frame, (w_inf, h_inf), interpolation=cv2.INTER_AREA)
                    inverse_scale = 1.0 / scale_factor 
                else:
                    inference_frame = original_frame
                    inverse_scale = 1.0

                result_generator = inferencer(inference_frame, return_vis=False)
                result = next(result_generator)
                predictions = result.get('predictions', [])
                
                frame_record = {
                    "frame_index": current_frame_idx,
                    "timestamp_sec": current_frame_idx / original_fps if original_fps > 0 else 0,
                    "keypoints": []
                }
                
                if predictions and len(predictions[0]) > 0:
                    instance = predictions[0][0]
                    raw_keypoints = instance.get('keypoints', [])
                    keypoint_scores = instance.get('keypoint_scores', [])
                    
                    valid_projected_keypoints = {}
                    
                    for i, (kp, score) in enumerate(zip(raw_keypoints, keypoint_scores)):
                        if i in allowed_keypoints:
                            true_x = float(kp[0] * inverse_scale)
                            true_y = float(kp[1] * inverse_scale)
                            
                            valid_projected_keypoints[i] = (true_x, true_y, float(score))
                            
                            frame_record["keypoints"].append({
                                "id": i,
                                "anatomy": ANATOMY_LABELS.get(i, "Unknown"),
                                "x": true_x, 
                                "y": true_y, 
                                "confidence": float(score)
                            })
                    
                    for link in skeleton_links:
                        idx1, idx2 = link
                        if idx1 in valid_projected_keypoints and idx2 in valid_projected_keypoints:
                            pt1_data = valid_projected_keypoints[idx1]
                            pt2_data = valid_projected_keypoints[idx2]
                            
                            if pt1_data[2] > 0.4 and pt2_data[2] > 0.4:
                                pt1 = (int(pt1_data[0]), int(pt1_data[1]))
                                pt2 = (int(pt2_data[0]), int(pt2_data[1]))
                                cv2.line(original_frame, pt1, pt2, (255, 255, 0), thickness=3)
                    
                    for i, data in valid_projected_keypoints.items():
                        if data[2] > 0.4:
                            pt = (int(data[0]), int(data[1]))
                            cv2.circle(original_frame, pt, radius=6, color=(255, 255, 0), thickness=-1)
                            
                            label = ANATOMY_LABELS.get(i, "")
                            text_org = (pt[0] + 8, pt[1] - 8)
                            cv2.putText(
                                original_frame, label, text_org, 
                                cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.7, 
                                color=(0, 255, 255), thickness=2, lineType=cv2.LINE_AA
                            )
                
                perspective_data["frames"].append(frame_record)
                
                out_video.write(original_frame)
                
                frame_rgb = cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB", width='stretch')
                
                current_frame_idx += 1
        
        cap.release()
        out_video.release() 
        
        progress_bar.empty()
        status_text.empty()
        frame_placeholder.empty()
        
        # Guardamos dentro de la llave específica sin sobreescribir la estructura maestra
        st.session_state['inference_registry'][selected_angle] = {
            "data": perspective_data,
            "video_path": processed_filename
        }
        
        st.rerun()