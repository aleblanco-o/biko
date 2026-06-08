import streamlit as st

st.set_page_config(page_title="Step 1: Profile and Goals")

st.title("Step 1: Rider Profile and Objective Assessment")
st.write("Prior to assessing the bicycle, it is imperative to establish the rider's baseline metrics and primary objectives.")

# --- SECTION 1: BASELINE METRICS ---
st.header("1. Baseline Metrics")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=10, max_value=100, value=30, step=1)
    gender = st.selectbox("Gender", ["Male", "Female", "Other/Prefer not to disclose"])

with col2:
    # Strictly adhering to the International System of Units (SI)
    height_cm = st.number_input("Height (cm)", min_value=100, max_value=230, value=175, step=1)
    weight_kg = st.number_input("Weight (kg)", min_value=30, max_value=150, value=70, step=1)

# --- SECTION 2: DISCIPLINE AND VOLUME ---
st.header("2. Discipline and Training Volume")
discipline = st.selectbox(
    "Primary Cycling Discipline",
    ["Road", "Gravel", "MTB", "Triathlon / Time Trial (TT)", "Urban / Commuting"]
)

hours_per_week = st.select_slider(
    "Average Training Volume (Hours per week)",
    options=["Under 2h", "2 - 5h", "5 - 10h", "Over 10h"]
)

# Dynamic insight based on volume
if hours_per_week == "Under 2h":
    st.info("Biomechanical Insight: With a lower training volume, the musculoskeletal system has limited time to adapt to aggressive postures. Adjustments should remain conservative to prevent overstrain.")
elif hours_per_week == "Over 10h":
    st.success("Biomechanical Insight: High training volume suggests a substantial degree of physiological adaptation. In this cohort, minor adjustments (micro-adjustments) can significantly impact both performance output and injury mitigation.")

# --- SECTION 3: PRIMARY OBJECTIVE ---
st.header("3. Primary Objective")
st.write("The optimal fit parameters are dictated by the rider's primary goal. Goal setting is the foundational pillar of the fitting process.")

primary_goal = st.selectbox(
    "Primary Objective of this Fit",
    [
        "Select an objective...",
        "Increase Comfort / Reduce Pain",
        "Improve Performance / Aerodynamics",
        "Injury Prevention",
        "Endurance / Long Distance"
    ]
)

# Dynamic insights based on goal and discipline combination
if primary_goal != "Select an objective...":
    if primary_goal == "Increase Comfort / Reduce Pain":
        if discipline == "Urban / Commuting":
             st.warning("Strategic Adjustment: For urban commuting prioritizing comfort, an upright posture is paramount. The algorithm will elevate the handlebar position to reduce load on the upper extremities and cervical spine, sacrificing aerodynamic efficiency for situational awareness.")
        else:
             st.warning("Strategic Adjustment: The 'fit window' will be relaxed. The protocol aims to position articular joints within their most neutral ranges to mitigate lumbar and cervical strain.")
             
    elif primary_goal == "Improve Performance / Aerodynamics":
        if discipline in ["Triathlon / Time Trial (TT)", "Road"]:
            st.error("Strategic Adjustment: The primary objective is to minimize frontal surface area to reduce aerodynamic drag. This necessitates lowering the handlebar stack and potentially advancing the saddle. Warning: The viability of this aggressive posture is strictly contingent upon the flexibility assessment in the subsequent phase.")
        else:
            st.error("Strategic Adjustment: Saddle height and fore/aft position will be optimized to maximize torque and power transfer at bottom dead center (BDC) of the pedal stroke.")
            
    elif primary_goal == "Injury Prevention":
        st.info("Strategic Adjustment: A conservative protocol will be applied. The subsequent phase will determine if the subject is a 'micro-adjuster' (highly sensitive to millimeter deviations) or a 'macro-absorber'. Cleat interface and saddle height will be prioritized to protect the patellofemoral joint.")
        
    elif primary_goal == "Endurance / Long Distance":
        st.success("Strategic Adjustment: In endurance cycling, sustainability equates to velocity. The protocol seeks an optimal equilibrium: a posture efficient enough for sustained power output, yet sufficiently relaxed to prevent neuromuscular fatigue from compromising performance over extended durations.")

# --- SAVE AND PROCEED ---
st.markdown("---")
if st.button("Save Data and Proceed to Step 2"):
    if primary_goal == "Select an objective...":
        st.error("Error: Please select a primary objective to proceed.")
    else:
        # Update session state dictionary
        st.session_state['user_data'].update({
            "age": age,
            "gender": gender,
            "height_cm": height_cm,
            "weight_kg": weight_kg,
            "discipline": discipline,
            "hours_per_week": hours_per_week,
            "primary_goal": primary_goal
        })
        st.success("Data successfully recorded. Please navigate to 'Step 2: Pain History and Mobility Assessment' via the sidebar menu.")