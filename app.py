import streamlit as st

# Global page configuration
st.set_page_config(
    page_title="BikeFit Pro Assessment",
    layout="centered"
)

st.title("BikeFit Pro Assessment Protocol")
st.write("""
An optimal bicycle fit begins with a comprehensive understanding of the rider's physiological and biomechanical parameters, rather than immediate mechanical adjustments. Based on established biomechanical principles, this application will determine your optimal 'fit window'.

Please select 'Profile and Goals' from the sidebar menu to initiate the assessment.
""")

# Initialize session state variables for cross-page data retention
if 'user_data' not in st.session_state:
    st.session_state['user_data'] = {}