import cv2
import numpy as np
import tensorflow as tf
from PIL import Image


def find_last_conv_layer(model: tf.keras.Model) -> str:
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.Model):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    return sub.name
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("Tidak ditemukan layer Conv2D untuk Grad-CAM.")


def generate_gradcam(
    model: tf.keras.Model,
    img_pil: Image.Image,
    preprocess_fn,
    class_index: int | None = None,
    alpha: float = 0.42,
):
    img_resized = img_pil.convert("RGB").resize((224, 224))
    arr = np.asarray(img_resized, dtype=np.float32)
    inp = preprocess_fn(np.expand_dims(arr.copy(), axis=0))

    last_conv_name = find_last_conv_layer(model)

    conv_layer = None
    for layer in model.layers:
        if layer.name == last_conv_name:
            conv_layer = layer
            break
        if isinstance(layer, tf.keras.Model):
            for sub in layer.layers:
                if sub.name == last_conv_name:
                    conv_layer = sub
                    break

    if conv_layer is None:
        return img_resized, None

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[conv_layer.output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(inp, training=False)
        if isinstance(predictions, list):
            predictions = predictions[0]
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0].numpy()
    pooled_grads = pooled_grads.numpy()

    for i in range(pooled_grads.shape[-1]):
        conv_outputs[:, :, i] *= pooled_grads[i]

    heatmap = np.mean(conv_outputs, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = np.uint8(arr * (1 - alpha) + heatmap_color * alpha)
    return Image.fromarray(overlay), float(predictions[0][class_index])