"""
app.py
======
A simple web interface: upload a chest X-ray, get a prediction + confidence
per class + a Grad-CAM heatmap showing where the model is "looking". This is
the piece that matches what you described: "upload our chest xrays... shows
us the condition of the lungs".

Run it with:
    streamlit run app.py

(run this from inside the `app/` folder, or adjust the sys.path line below)
"""

import os
import sys

import numpy as np
import streamlit as st
import torch
from PIL import Image

# Make src/ importable from this app/ folder
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import config
from model import VGG19CapsNet
from dataset import build_transforms
from gradcam import GradCAM, overlay_heatmap
import auth

st.set_page_config(page_title="Lung Disease Classifier", page_icon="🫁", layout="centered")


# ---------------------------------------------------------------------------
# LOGIN GATE
# ---------------------------------------------------------------------------
# `st.session_state` persists across reruns for one user's browser session
# (Streamlit reruns the whole script top-to-bottom on every interaction, so
# without session_state we'd "forget" that someone logged in as soon as they
# clicked anything).
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username = None


def show_login_page():
    st.title("🫁 Chest X-Ray Lung Disease Classifier")
    st.caption("Please log in or create an account to continue.")

    tab_login, tab_signup = st.tabs(["Log In", "Sign Up"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log In")
        if submitted:
            success, message = auth.login(username, password)
            if success:
                st.session_state.logged_in = True
                st.session_state.username = username.strip().lower()
                st.rerun()
            else:
                st.error(message)

    with tab_signup:
        with st.form("signup_form"):
            new_username = st.text_input("Choose a username")
            new_email = st.text_input("Email (optional)")
            new_password = st.text_input("Choose a password", type="password")
            confirm_password = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button("Create Account")
        if submitted:
            if new_password != confirm_password:
                st.error("Passwords do not match.")
            else:
                success, message = auth.signup(new_username, new_password, new_email)
                if success:
                    st.success(message + " Switch to the Log In tab.")
                else:
                    st.error(message)


if not st.session_state.logged_in:
    show_login_page()
    st.stop()  # don't render anything below until logged in

# Logged in from here on -- show a logout option in the sidebar.
with st.sidebar:
    st.write(f"Logged in as **{st.session_state.username}**")
    if st.button("Log Out"):
        st.session_state.logged_in = False
        st.session_state.username = None
        st.rerun()

    st.divider()
    st.subheader("Your recent predictions")
    history = auth.get_prediction_history(st.session_state.username)
    if not history:
        st.caption("No predictions yet.")
    else:
        for entry in history:
            ts = entry["timestamp"].strftime("%Y-%m-%d %H:%M")
            st.caption(f"{ts} — {entry['predicted_class']} ({entry['confidence']*100:.0f}%)")


@st.cache_resource
def load_model():
    checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=config.DEVICE)
    class_names = checkpoint["class_names"]
    model = VGG19CapsNet(
        num_classes=len(class_names),
        primary_num_caps=config.PRIMARY_NUM_CAPS,
        primary_caps_dim=config.PRIMARY_CAPS_DIM,
        digit_caps_dim=config.DIGIT_CAPS_DIM,
        num_routing=config.NUM_ROUTING_ITERS,
        use_reconstruction=config.USE_RECONSTRUCTION,
        freeze_until_layer=config.FREEZE_UNTIL_LAYER,
        pretrained=False,
    ).to(config.DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, class_names


st.title("🫁 Chest X-Ray Lung Disease Classifier")
st.caption("Hybrid VGG19 + Capsule Network  |  Educational / research demo — NOT a medical device")

if not os.path.exists(config.BEST_MODEL_PATH):
    st.error(
        f"No trained model found at `{config.BEST_MODEL_PATH}`. "
        "Run `python src/train.py` first to train and save a model."
    )
    st.stop()

model, class_names = load_model()

uploaded_file = st.file_uploader("Upload a chest X-ray image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    pil_image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.image(pil_image, caption="Uploaded X-ray", use_container_width=True)

    transform = build_transforms(train=False)
    tensor = transform(pil_image).unsqueeze(0).to(config.DEVICE)

    with torch.no_grad():
        _, probs, _ = model(tensor)
    probs_np = probs.cpu().numpy()[0]
    ranked = sorted(zip(class_names, probs_np), key=lambda x: -x[1])
    top_class, top_conf = ranked[0]

    with col2:
        st.subheader(f"Prediction: {top_class}")
        st.metric("Confidence", f"{top_conf*100:.1f}%")

    # Record this prediction under the logged-in user (best-effort; never
    # blocks the UI if the database is briefly unreachable).
    auth.log_prediction(st.session_state.username, top_class, float(top_conf))

    st.subheader("Class probabilities")
    st.bar_chart({cls: float(p) for cls, p in ranked})

    st.subheader("Where is the model looking? (Grad-CAM)")
    st.caption(
        "Red/yellow regions contributed most to the prediction. "
        "Use this to sanity-check whether the model is focusing on the lungs "
        "rather than an irrelevant part of the image."
    )
    cam = GradCAM(model)
    heatmap, _, _ = cam.generate(tensor, class_idx=class_names.index(top_class))
    resized_original = np.array(pil_image.resize((config.IMAGE_SIZE, config.IMAGE_SIZE)))
    overlay = overlay_heatmap(resized_original, heatmap)
    st.image(overlay, caption="Grad-CAM attention overlay", use_container_width=True)

    st.info(
        "⚠️ This is a student research project, not a certified diagnostic tool. "
        "Predictions should never be used for actual clinical decisions."
    )
