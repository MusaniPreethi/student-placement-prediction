"""Simple dashboard. Run with:  streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st

model = joblib.load("model.pkl")

st.title("Student Placement Predictor")
st.caption("Demo trained on synthetic data. Not for real decisions.")

student = {
    "cgpa": st.slider("CGPA", 5.0, 10.0, 7.0, 0.1),
    "internships": st.number_input("Internships", 0, 3, 1),
    "projects": st.number_input("Projects", 0, 5, 2),
    "aptitude_score": st.slider("Aptitude score", 20, 100, 65),
    "communication_score": st.slider("Communication (1-10)", 1, 10, 6),
    "backlogs": st.number_input("Backlogs", 0, 3, 0),
}

if st.button("Predict"):
    chance = model.predict_proba(pd.DataFrame([student]))[0][1]
    if chance >= 0.5:
        st.success(f"Likely to be placed (probability {chance:.0%})")
    else:
        st.error(f"Less likely to be placed (probability {chance:.0%})")
