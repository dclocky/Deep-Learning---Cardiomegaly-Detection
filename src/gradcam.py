import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.cm as cm

def get_middle_conv_layer(model):
    conv_layers = [layer.name for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)]
    if not conv_layers:
        raise ValueError("No Conv2D layers found in the model.")
    return conv_layers[len(conv_layers)//2]

def get_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    if np.max(heatmap) == 0:
        return heatmap
    return heatmap / np.max(heatmap)

def overlay_gradcam(img, heatmap, alpha=0.4):
    heatmap = np.uint8(255 * heatmap)
    jet = plt.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]

    jet_heatmap = tf.image.resize(
        np.expand_dims(jet_heatmap, 0),
        (img.shape[0], img.shape[1])
    ).numpy()[0]

    img_float = img.astype(np.float32)/255.0 if img.max() > 1 else img
    superimposed_img = (1 - alpha) * img_float + alpha * jet_heatmap
    return np.clip(superimposed_img, 0, 1)



plt.figure(figsize=(19, 10))
label_map = {0: 'Cardiomegaly', 1: 'No Finding'}
middle_conv_layer = get_middle_conv_layer(model)
print("Using middle Conv2D layer for Grad-CAM:", middle_conv_layer)

for i in range(9):
    r = np.random.randint(0, x_test.shape[0])
    img = x_test[r]
    actual_class = int(y_test[r])
    actual_label = label_map[actual_class]

    img_array = tf.expand_dims(
        tf.keras.applications.efficientnet.preprocess_input(
            tf.image.resize(img, (224, 224))
        ),
        axis=0
    )

    probs = model.predict(img_array, verbose=0)
    prob_scalar = probs[0][0]
    pred_class = 1 if prob_scalar > 0.5 else 0
    pred_label = label_map[pred_class]
    confidence = prob_scalar if pred_class == 1 else 1 - prob_scalar

    heatmap = get_gradcam_heatmap(img_array, model, last_conv_layer_name=middle_conv_layer)
    gradcam_img = overlay_gradcam(img, heatmap)

    color = "green" if pred_class == actual_class else "red"
    plt.subplot(3, 3, i+1)
    plt.imshow(gradcam_img)
    plt.title(f"Actual: {actual_label}\nPred: {pred_label} ({confidence:.2f})", color=color, fontsize=10)
    plt.xticks([]), plt.yticks([])

plt.tight_layout()
plt.show()
