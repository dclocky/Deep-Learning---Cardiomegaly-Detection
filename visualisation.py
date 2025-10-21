"""
visualisation.py
----------------
Visualisation utilities for the Cardiomegaly Detection CNN project.

Generates:
1. Training and validation accuracy/loss curves
2. Confusion matrix heatmap
3. ROC curve
4. Class distribution bar chart
5. Random prediction previews
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import Image


BASE_DIR = "data"   
MODEL_PATH = "models/cardiomegaly_model.keras"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CATEGORIES = ["Cardiomegaly", "No Finding"]


print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)


print("Loading test dataset...")
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    os.path.join(BASE_DIR, "test"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)


print("Generating predictions...")
y_pred = model.predict(test_generator)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = test_generator.classes
class_labels = list(test_generator.class_indices.keys())


cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_labels, yticklabels=class_labels)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.show()


print("\nClassification Report:")
print(classification_report(y_true, y_pred_classes, target_names=class_labels))


if y_pred.shape[1] == 2:
    fpr, tpr, _ = roc_curve(y_true, y_pred[:, 1])
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f"ROC Curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("outputs/roc_curve.png")
    plt.show()


print("Visualising class distribution...")
train_dir = os.path.join(BASE_DIR, "train")
counts = [len(os.listdir(os.path.join(train_dir, cls))) for cls in CATEGORIES]

plt.figure(figsize=(5, 4))
sns.barplot(x=CATEGORIES, y=counts, palette="pastel")
plt.title("Training Set Class Distribution")
plt.ylabel("Image Count")
plt.tight_layout()
plt.savefig("outputs/class_distribution.png")
plt.show()


print("Generating random prediction previews...")
sample_indices = np.random.choice(len(y_true), 6, replace=False)
plt.figure(figsize=(12, 6))
for i, idx in enumerate(sample_indices):
    img_path = test_generator.filepaths[idx]
    img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
    pred_class = class_labels[y_pred_classes[idx]]
    true_class = class_labels[y_true[idx]]
    color = "green" if pred_class == true_class else "red"
    plt.subplot(2, 3, i+1)
    plt.imshow(img)
    plt.title(f"Pred: {pred_class}\nTrue: {true_class}", color=color)
    plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/sample_predictions.png")
plt.show()

print("Visualisations complete. Saved in /outputs/")
