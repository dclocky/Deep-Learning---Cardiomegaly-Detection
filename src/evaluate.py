import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix,
    roc_curve, auc, classification_report, balanced_accuracy_score
)
import seaborn as sns
import matplotlib.pyplot as plt

from src.data_loader import load_dataset
from src.pipeline import create_pipeline

x_test, y_test = load_dataset("test")
x_test = x_test.astype("float32") / 255.0
test_ds = create_pipeline(x_test, y_test)

model = tf.keras.models.load_model("models/best_model_alexnet.keras")

test_loss, test_acc = model.evaluate(test_ds, verbose=1)
print(f"✅ Test Loss: {test_loss:.4f}")
print(f"✅ Test Accuracy: {test_acc:.4f}")

y_pred_probs = model.predict(test_ds).ravel()
y_pred = (y_pred_probs > 0.5).astype(int)

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
confusion = confusion_matrix(y_test, y_pred)
fpr, tpr, _ = roc_curve(y_test, y_pred_probs)
auc_score = auc(fpr, tpr)
balanced_acc = balanced_accuracy_score(y_test, y_pred)

print("\n=== Metrics ===")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"AUC: {auc_score:.4f}")
print(f"Balanced Accuracy: {balanced_acc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Cardiomegaly", "No Finding"]))

sns.heatmap(
    confusion,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Cardiomegaly", "No Finding"],
    yticklabels=["Cardiomegaly", "No Finding"]
)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {auc_score:.2f}")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()
