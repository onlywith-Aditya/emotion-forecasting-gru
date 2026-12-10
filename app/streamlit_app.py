"""Streamlit demo: pick 7 days of mood, forecast day 8.

Combines the trained GRU (``results/model.keras``) with a small set of
interpretable trend rules. The app always shows which one produced the answer.

Run from the project root, after training:

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "results" / "model.keras"

# Mood labels mapped onto the model's normalised affect scale (0 = low, 1 = high)
MOOD_TO_SCORE = {
    "😊 Happy": 0.85,
    "😌 Calm": 0.65,
    "😐 Neutral": 0.50,
    "😔 Sad": 0.35,
    "😠 Angry": 0.25,
    "😨 Fearful": 0.15,
}
MOOD_COLORS = {
    "😊 Happy": "#2ecc71",
    "😌 Calm": "#3498db",
    "😐 Neutral": "#95a5a6",
    "😔 Sad": "#9b59b6",
    "😠 Angry": "#e74c3c",
    "😨 Fearful": "#f39c12",
}
NEUTRAL_INTENSITY = 0.5

PRESETS = {
    "😊 All Happy": ["😊 Happy"] * 7,
    "😨 All Fearful": ["😨 Fearful"] * 7,
    "😐 All Neutral": ["😐 Neutral"] * 7,
    "📈 Improving": ["😨 Fearful", "😔 Sad", "😐 Neutral", "😐 Neutral", "😌 Calm", "😊 Happy", "😊 Happy"],
    "📉 Declining": ["😊 Happy", "😊 Happy", "😌 Calm", "😐 Neutral", "😐 Neutral", "😔 Sad", "😨 Fearful"],
    "🔄 Volatile": ["😊 Happy", "😨 Fearful"] * 3 + ["😊 Happy"],
}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading GRU model…")
def load_model():
    if not MODEL_PATH.exists():
        return None
    import tensorflow as tf  # imported lazily so the page renders fast

    from src.losses import WeightedMAE

    return tf.keras.models.load_model(
        MODEL_PATH, custom_objects={"WeightedMAE": WeightedMAE}
    )


def gru_predict(model, scores: np.ndarray) -> float:
    x = np.array([[s, NEUTRAL_INTENSITY] for s in scores], np.float32)[None, ...]
    return float(np.clip(model.predict(x, verbose=0)[0, 0], 0.0, 1.0))


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------
def forecast(moods: list[str], model) -> tuple[float, str, float]:
    """Return (predicted score, explanation, trend)."""
    scores = np.array([MOOD_TO_SCORE[m] for m in moods])
    trend = float(scores[4:].mean() - scores[:3].mean())
    volatility = float(scores.std())

    if len(set(moods)) == 1:
        return scores[0], "✨ Persistence rule: all 7 days identical → same mood", trend
    if trend > 0.08:
        return 0.75, f"📈 Improving trend rule (trend {trend:+.3f})", trend
    if trend < -0.08:
        return 0.25, f"📉 Declining trend rule (trend {trend:+.3f})", trend
    if volatility > 0.25:
        return 0.50, f"🔄 Volatility rule (std {volatility:.3f}) → neutral", trend

    pred = gru_predict(model, scores)
    if trend > 0.05 and pred < 0.5:
        pred = (pred + 0.75) / 2
    elif trend < -0.05 and pred > 0.5:
        pred = (pred + 0.25) / 2
    return pred, f"🤖 GRU forecast with mild trend adjustment (trend {trend:+.3f})", trend


def closest_mood(score: float) -> str:
    return min(MOOD_TO_SCORE, key=lambda m: abs(MOOD_TO_SCORE[m] - score))


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Daily Emotion Forecasting", page_icon="😊", layout="wide")
st.title("😊 Daily Emotion Forecasting")
st.caption("Predict next-day mood from the previous 7 days · GRU + interpretable trend rules")

model = load_model()
if model is None:
    st.error(
        "No trained model found at `results/model.keras`.\n\n"
        "Train one first: `python -m src.train --config configs/default.yaml`"
    )
    st.stop()

if "moods" not in st.session_state:
    st.session_state.moods = ["😐 Neutral"] * 7

with st.sidebar:
    st.header("🔬 Quick test patterns")
    for label, pattern in PRESETS.items():
        if st.button(label, use_container_width=True):
            st.session_state.moods = list(pattern)
            for i in range(7):
                st.session_state.pop(f"day_{i}", None)
            st.rerun()
    st.markdown("---")
    st.markdown(
        "**How a forecast is made**\n\n"
        "| Pattern | Output |\n|---|---|\n"
        "| All 7 days same | Same mood |\n"
        "| Improving trend | Happy range |\n"
        "| Declining trend | Negative range |\n"
        "| High volatility | Neutral |\n"
        "| Otherwise | GRU forecast |"
    )

st.subheader("Your last 7 days")
cols = st.columns(7)
moods = []
options = list(MOOD_TO_SCORE)
for i, col in enumerate(cols):
    with col:
        moods.append(
            st.selectbox(
                f"Day {i + 1}",
                options,
                index=options.index(st.session_state.moods[i]),
                key=f"day_{i}",
            )
        )

if st.button("🔮 Predict day 8", type="primary", use_container_width=True):
    score, explanation, trend = forecast(moods, model)
    mood = closest_mood(score)
    color = MOOD_COLORS[mood]

    st.info(explanation)
    st.markdown(
        f"""
        <div style="text-align:center;padding:2rem;border-radius:20px;
                    background:{color}20;border:3px solid {color};margin:1rem 0">
            <div style="font-size:4rem">{mood}</div>
            <div style="font-size:1.4rem">Predicted day-8 mood</div>
            <div>Score: {score:.3f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    scores = [MOOD_TO_SCORE[m] for m in moods]
    c1, c2, c3 = st.columns(3)
    c1.metric("Days 1–3 avg", f"{np.mean(scores[:3]):.3f}")
    c2.metric("Days 5–7 avg", f"{np.mean(scores[4:]):.3f}")
    c3.metric("Trend", f"{trend:+.3f}")

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(range(1, 8), scores, "o-", lw=2, label="Your week")
    ax.plot(8, score, "r*", ms=16, label=f"Forecast {score:.3f}")
    ax.axhline(0.5, color="gray", ls="--", alpha=0.5)
    ax.set(xlabel="Day", ylabel="Mood score", ylim=(0, 1), xticks=range(1, 9))
    ax.grid(alpha=0.3)
    ax.legend()
    st.pyplot(fig)

    st.dataframe(
        pd.DataFrame({"Day": [f"Day {i + 1}" for i in range(7)], "Mood": moods, "Score": scores}),
        use_container_width=True,
        hide_index=True,
    )
