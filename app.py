"""Streamlit demo for YouTube video category classification."""

from pathlib import Path

import joblib
import streamlit as st
from text_utils import combine_text


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "results" / "youtube_category_model.joblib"


@st.cache_resource
def load_model_bundle():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="YouTube Category Classifier", page_icon="▶️", layout="centered")
st.title("YouTube Video Category Classifier")
st.write(
    "Enter a video's title, tags, and description. The model suggests one of the "
    "14 categories retained for training. It was trained on historical US trending videos."
)

bundle = load_model_bundle()
model = bundle["model"]
category_names = bundle["category_names"]
model_name = bundle["best_model_name"]

with st.form("video_fields"):
    title = st.text_input("Video title")
    tags = st.text_area("Tags", help="Separate tags with | or commas.")
    description = st.text_area("Description", height=160)
    submitted = st.form_submit_button("Predict category", type="primary")

if submitted:
    if not title.strip() and not tags.strip() and not description.strip():
        st.warning("Enter at least a title, tags, or description.")
    else:
        text = combine_text(title, tags.replace(",", " "), description)
        prediction = str(model.predict([text])[0])
        st.success(f"Suggested category: **{category_names.get(prediction, prediction)}**")
        if hasattr(model, "decision_function"):
            scores = model.decision_function([text])[0]
        elif hasattr(model, "predict_proba"):
            scores = model.predict_proba([text])[0]
        else:
            scores = model.predict_log_proba([text])[0]
        classes = [str(c) for c in model.classes_]
        ranked = sorted(zip(classes, scores), key=lambda item: item[1], reverse=True)[:3]
        st.caption("Top model scores (relative scores, not calibrated probabilities)")
        for category_id, score in ranked:
            st.write(f"{category_names.get(category_id, category_id)} — {score:.3f}")

with st.expander("About this model"):
    st.write(f"Selected model: {model_name}.")
    st.write(
        "The classifier uses TF-IDF features from title, tags, and description. "
        "The dataset contained repeated daily snapshots; training retained one first-trending "
        "record per video. Channels were kept separate between training and test data. "
        "Two categories with fewer than 20 examples were excluded from training."
    )
