from agents.modality_agent import detect_modality
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

# ---------------- LOAD MODEL ----------------
model = load_model("models/chest_model.keras")

# Force model build once
dummy = np.zeros((1, 224, 224, 3))
model.predict(dummy)


# ---------------- GRAD-CAM FUNCTION ----------------
def generate_gradcam(model, img_array):
    try:
        # Base MobileNet model
        base_model = model.layers[0]

        # Best spatial layer
        last_conv_layer = base_model.get_layer("out_relu")

        # Feature extractor
        feature_extractor = tf.keras.models.Model(
            inputs=base_model.input,
            outputs=last_conv_layer.output
        )

        # Build classifier head manually
        classifier_input = tf.keras.Input(shape=last_conv_layer.output.shape[1:])
        x = classifier_input

        for layer in model.layers[1:]:
            x = layer(x)

        classifier_model = tf.keras.Model(classifier_input, x)

        with tf.GradientTape() as tape:
            conv_outputs = feature_extractor(img_array)
            tape.watch(conv_outputs)
            predictions = classifier_model(conv_outputs)
            pred_index = tf.argmax(predictions[0])
            loss = predictions[:, pred_index]

        grads = tape.gradient(loss, conv_outputs)

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs * pooled_grads
        heatmap = tf.reduce_sum(heatmap, axis=-1)

        heatmap = tf.maximum(heatmap, 0)

        if tf.reduce_max(heatmap) == 0:
            return None

        heatmap /= tf.reduce_max(heatmap)

        return heatmap.numpy()

    except Exception as e:
        print("GradCAM Error:", e)
        return None


# ---------------- MAIN ANALYSIS FUNCTION ----------------
def analyze_image(image_path):

    modality = detect_modality(image_path)

    img = cv2.imread(image_path)
    if img is None:
        return None, None, modality, "Invalid image"

    # Resize + normalize
    img_resized = cv2.resize(img, (224, 224))
    img_norm = img_resized.astype("float32") / 255.0
    img_input = np.expand_dims(img_norm, axis=0)

    # 🔥 Always run Grad-CAM (chest-only project)
    prediction = model.predict(img_input)[0][0]

    predictions = {
        "Pneumonia": float(prediction),
        "Normal": float(1 - prediction)
    }

    heatmap = generate_gradcam(model, img_input)

    if heatmap is not None:

        heatmap = cv2.resize(heatmap, (224, 224))
        heatmap = np.uint8(255 * heatmap)

        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        original_uint8 = np.uint8(255 * img_norm)

        superimposed = cv2.addWeighted(
            original_uint8, 0.4,
            heatmap_color, 0.6,
            0
        )

        base, ext = os.path.splitext(image_path)
        heatmap_path = base + "_heatmap.jpg"

        cv2.imwrite(heatmap_path, superimposed)

    else:
        heatmap_path = image_path

    return predictions, heatmap_path, modality, None