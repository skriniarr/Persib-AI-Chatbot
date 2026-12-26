"""Streamlit entry point for Persib AI Chatbot."""

from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Persib AI Chatbot | Ruang Bobotoh",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# The local HTML contains its own model weights. Each browser runs its own
# predictions and maintains its own chat state, including across chat turns.
st.html("""
<style>
    .stApp, [data-testid="stMain"] {background: #f3f6fc;}
    [data-testid="stMainBlockContainer"] {
        max-width: none;
        padding: 0;
    }
    [data-testid="stHeader"] {background: transparent; pointer-events: none; display: none !important;}
    [data-testid="stMain"] iframe {
        display: block;
        border: 0;
        height: 100vh !important;
        height: 100dvh !important;
    }
</style>
""")
st.iframe(Path(__file__).with_name("PersibAI.html"), height=850, alt="Persib AI Chatbot")
