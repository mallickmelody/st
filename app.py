import streamlit as st
import random
import time
import pandas as pd
import numpy as np
import pickle

# ---------------- Load ML model & scaler ----------------
model = pickle.load(open("stroop_model.pkl", "rb"))
scaler = pickle.load(open("stroop_scaler.pkl", "rb"))

# ---------------- Stroop Config ----------------
COLOR_NAMES = ["RED", "GREEN", "BLUE", "YELLOW"]
COLOR_HEX = {
    "RED": "#d62828",
    "GREEN": "#2a9d8f",
    "BLUE": "#0077b6",
    "YELLOW": "#f4d35e"
}
NUM_QUESTIONS = 20
ISI = 0.3  # inter-trial interval

# ---------------- Norms Table ----------------
INTERFERENCE_NORMS = {
    (18,29): {"mean": 0.06, "std": 0.015},
    (30,39): {"mean": 0.07, "std": 0.018},
    (40,49): {"mean": 0.08, "std": 0.020},
    (50,59): {"mean": 0.10, "std": 0.025},
    (60,69): {"mean": 0.12, "std": 0.030},
    (70,79): {"mean": 0.14, "std": 0.035},
}

# ---------------- Helper Functions ----------------
def make_trial():
    word = random.choice(COLOR_NAMES)
    ink = random.choice(COLOR_NAMES)
    return {"word": word, "ink": ink}

def show_stimulus(trial):
    st.markdown(
        f"<div style='text-align:center; margin-top:50px;'>"
        f"<span style='font-size:100px; font-weight:700; color:{COLOR_HEX[trial['ink']]};'>{trial['word']}</span>"
        f"</div>", unsafe_allow_html=True
    )

def record_response(trial, response, rt):
    correct = int(response.upper() == trial["ink"][0])
    st.session_state.results.append({
        "word": trial["word"],
        "ink": trial["ink"],
        "response": response.upper(),
        "correct": correct,
        "rt": rt
    })

def compute_interference(df):
    """Compute Stroop interference (incongruent RT - congruent RT)"""
    congruent_rts = df[df["word"] == df["ink"]]["rt"]
    incongruent_rts = df[df["word"] != df["ink"]]["rt"]
    mean_cong = congruent_rts.mean() if not congruent_rts.empty else 0
    mean_incong = incongruent_rts.mean() if not incongruent_rts.empty else 0
    interference = mean_incong - mean_cong
    return interference, mean_cong, mean_incong

def compute_z_score(user_age, interference):
    """Compute z-score relative to age norms"""
    for age_range, norm in INTERFERENCE_NORMS.items():
        if age_range[0] <= user_age <= age_range[1]:
            z = (interference - norm["mean"]) / norm["std"]
            return z
    return None

# ---------------- Session State ----------------
if "stage" not in st.session_state:
    st.session_state.stage = "instructions"
if "trials" not in st.session_state:
    st.session_state.trials = [make_trial() for _ in range(NUM_QUESTIONS)]
if "current_idx" not in st.session_state:
    st.session_state.current_idx = 0
if "results" not in st.session_state:
    st.session_state.results = []
if "start_time" not in st.session_state:
    st.session_state.start_time = None
if "user_age" not in st.session_state:
    st.session_state.user_age = None

st.set_page_config(page_title="Stroop Test Z-Score", layout="centered")
st.title("🧠 Stroop Test with Z-Score & ML Prediction")
st.write("Select the **ink color** of the word as fast and accurately as possible.")

# ---------------- Instructions ----------------
if st.session_state.stage == "instructions":
    st.header("Instructions")
    st.markdown("""
        - You will see a color word displayed in colored ink.
        - Select the **color of the ink**, not the text.
        - Try to respond quickly and accurately.
    """)

    age_input = st.number_input(
        "Enter your age (years):", min_value=10, max_value=120, step=1
    )
    st.session_state.user_age = age_input

    if st.button("Start Test") and st.session_state.user_age is not None:
        st.session_state.stage = "test"
        st.session_state.current_idx = 0
        st.session_state.results = []
        st.session_state.start_time = None
        st.experimental_rerun()

# ---------------- Test ----------------
elif st.session_state.stage == "test":
    idx = st.session_state.current_idx
    if idx >= NUM_QUESTIONS:
        st.session_state.stage = "results"
        st.experimental_rerun()
    else:
        trial = st.session_state.trials[idx]
        st.write(f"Test {idx+1} / {NUM_QUESTIONS}")
        show_stimulus(trial)

        if st.session_state.start_time is None:
            st.session_state.start_time = time.time()

        cols = st.columns(4)
        clicked = None
        for i, color in enumerate(COLOR_NAMES):
            if cols[i].button(color):
                clicked = color[0]

        if clicked:
            rt = time.time() - st.session_state.start_time
            record_response(trial, clicked, rt)
            st.session_state.current_idx += 1
            st.session_state.start_time = None
            time.sleep(ISI)
            st.experimental_rerun()

# ---------------- Results ----------------
elif st.session_state.stage == "results":
    st.header("Results")
    df = pd.DataFrame(st.session_state.results)

    if df.empty:
        st.info("No data collected.")
    else:
        # Compute interference & z-score
        interference, mean_cong, mean_incong = compute_interference(df)
        z_score = compute_z_score(st.session_state.user_age, interference)

        st.write("### Test Summary")
        st.metric("Average Congruent RT (s)", f"{mean_cong:.3f}")
        st.metric("Average Incongruent RT (s)", f"{mean_incong:.3f}")
        st.metric("Interference (s)", f"{interference:.3f}")
        st.metric("Z-Score", f"{z_score:.2f}" if z_score is not None else "N/A")

        # ---------------- ML Prediction ----------------
        features = np.array([[st.session_state.user_age, mean_cong, mean_incong,
                              df["correct"].sum(), len(df)-df["correct"].sum(), interference]])
        features_scaled = scaler.transform(features)
        pred = model.predict(features_scaled)[0]
        st.write(f"### ML Predicted Zone: {pred}")

        # Trial-level table & download
        st.write("### Trial Details")
        st.dataframe(df)
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Results CSV", data=csv, file_name="stroop_results.csv", mime="text/csv")

    if st.button("Restart Test"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.experimental_rerun()
