import gradio as gr
import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("models/best_model_alexnet.keras")

def predict(img):
    img = np.expand_dims(img, axis=0)
    prob = model.predict(img)[0][0]
    return {"Cardiomegaly": float(prob), "No Finding": float(1 - prob)}

iface = gr.Interface(fn=predict, inputs="image", outputs="label")
iface.launch()

