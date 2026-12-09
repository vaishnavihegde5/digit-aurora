import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image, ImageFilter
import tensorflow as tf
from predictor import MODEL_PATH, prepare, confidence_compass

st.set_page_config(page_title="Digit Aurora", page_icon="✦")
st.title("✦ Digit Aurora")
st.caption("Draw a digit. The Confidence Compass tells you how much to trust the answer.")

if not MODEL_PATH.exists():
    st.warning("Train the model first: `python train.py --epochs 5`")
    st.stop()
model = tf.keras.models.load_model(MODEL_PATH)
canvas = st_canvas(fill_color="rgba(255,255,255,1)", stroke_width=18, stroke_color="#111827", background_color="#ffffff", height=280, width=280, drawing_mode="freedraw", key="digit")

if canvas.image_data is not None and canvas.image_data.max() > 0:
    image = Image.fromarray(canvas.image_data.astype("uint8"), "RGBA")
    result = confidence_compass(model.predict(prepare(image), verbose=0))
    left, right = st.columns(2)
    left.metric("Predicted digit", result["digit"], f"{result['confidence']:.1%} confidence")
    right.metric("Uncertainty", f"{result['uncertainty']:.1%}", "High = less certain")
    st.progress(result["confidence"])
    st.write("**Top 3:** " + " · ".join(f"{d}: {p:.1%}" for d, p in result["top3"]))
    if result["needs_review"]:
        st.info(f"Confidence Compass: take a second look — runner-up is {result['runner_up']} (margin {result['margin']:.1%}).")
