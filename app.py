import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Brain MRI Analysis System",
    page_icon="🧠",
    layout="wide",
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT_DIR, "models", "best_cnn_model.keras")
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_SIZE = (224, 224)


@st.cache_resource
def load_brain_model(model_path: str):
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            "Trained model not found. Add best_cnn_model.keras "
            "inside the repository's models/ directory."
        )
    return tf.keras.models.load_model(model_path)


def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize(IMG_SIZE)
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)


@st.cache_resource
def create_gradcam_components(_model):
    # Build the model before inspecting its layers.
    _model(tf.zeros((1, IMG_SIZE[0], IMG_SIZE[1], 3)), training=False)
    last_conv_layer = _model.get_layer("conv2d_3")
    conv_index = _model.layers.index(last_conv_layer)
    feature_extractor = tf.keras.Model(
        inputs=_model.inputs,
        outputs=last_conv_layer.output,
    )
    classifier_layers = _model.layers[conv_index + 1:]
    return feature_extractor, classifier_layers


def generate_gradcam(image_batch: np.ndarray, model):
    feature_extractor, classifier_layers = create_gradcam_components(model)

    with tf.GradientTape() as tape:
        conv_outputs = feature_extractor(image_batch, training=False)
        tape.watch(conv_outputs)
        predictions = conv_outputs
        for layer in classifier_layers:
            predictions = layer(predictions, training=False)
        class_index = tf.argmax(predictions[0])
        class_score = predictions[0, class_index]

    gradients = tape.gradient(class_score, conv_outputs)
    if gradients is None:
        raise RuntimeError(
            "Grad-CAM gradients could not be calculated. "
            "Check that the configured convolutional layer is compatible."
        )

    pooled_grads = tf.reduce_mean(gradients, axis=(0, 1, 2))
    feature_maps = conv_outputs[0]
    heatmap = feature_maps @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    return heatmap.numpy()


st.title("🧠 AI-Based Medical Image Analysis System")
st.subheader("Brain MRI Classification Using Deep Learning")
st.write(
    "Upload a brain MRI image to view the model's predicted class, "
    "class-wise confidence scores, and a Grad-CAM visualization."
)

uploaded_file = st.file_uploader(
    "Choose a brain MRI image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded brain MRI", width=350)

    if st.button("Analyze MRI Image", type="primary"):
        try:
            model = load_brain_model(MODEL_PATH)
            image_batch = preprocess_image(image)

            with st.spinner("Analyzing image..."):
                probabilities = model.predict(image_batch, verbose=0)[0]
                predicted_index = int(np.argmax(probabilities))
                heatmap = generate_gradcam(image_batch, model)

            st.success("Analysis completed.")
            st.metric("Predicted class", CLASS_NAMES[predicted_index].upper())
            st.metric(
                "Prediction confidence",
                f"{float(probabilities[predicted_index]) * 100:.2f}%",
            )

            confidence_df = pd.DataFrame(
                {
                    "Class": CLASS_NAMES,
                    "Confidence (%)": probabilities * 100,
                }
            )
            st.subheader("Class-wise confidence")
            st.bar_chart(confidence_df.set_index("Class"))

            heatmap_resized = cv2.resize(heatmap, IMG_SIZE)
            heatmap_color = cv2.applyColorMap(
                np.uint8(255 * heatmap_resized),
                cv2.COLORMAP_JET,
            )
            heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
            original = np.asarray(image.resize(IMG_SIZE))
            overlay = cv2.addWeighted(original, 0.6, heatmap_color, 0.4, 0)

            st.subheader("Explainable AI — Grad-CAM")
            col1, col2, col3 = st.columns(3)
            col1.image(original, caption="Original MRI")
            col2.image(heatmap_resized, caption="Grad-CAM heatmap")
            col3.image(overlay, caption="Grad-CAM overlay")

            report = pd.DataFrame(
                {"Class": CLASS_NAMES, "Confidence": probabilities}
            )
            st.download_button(
                "Download prediction report",
                data=report.to_csv(index=False).encode("utf-8"),
                file_name="brain_mri_prediction.csv",
                mime="text/csv",
            )
        except FileNotFoundError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.exception(exc)

st.divider()
st.warning(
    "**Research and educational use only.** This prototype is not clinically "
    "validated. Its predictions and Grad-CAM visualizations must not be used "
    "as a substitute for diagnosis by a qualified medical professional."
)
