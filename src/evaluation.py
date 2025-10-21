import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix,
    roc_curve, auc, classification_report, balanced_accuracy_score
)

test_loss, test_acc, test_auc = model.evaluate(test_ds, verbose=1)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test AUC: {test_auc:.4f}")

y_pred_probs = model.predict(test_ds).ravel()
y_pred = (y_pred_probs > 0.5).astype(int)
y_true = y_test

avg_prob_cardiomegaly = np.mean(1 - y_pred_probs)
avg_prob_no_finding = np.mean(y_pred_probs)
print("Average probability for Cardiomegaly:", avg_prob_cardiomegaly)
print("Average probability for No Finding:", avg_prob_no_finding)

precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
confusion = confusion_matrix(y_true, y_pred)
fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
auc_score = auc(fpr, tpr)

print("\n=== Basic Metrics ===")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"AUC (Overall): {auc_score:.4f}")
print("Confusion Matrix:\n", confusion)

TN, FP, FN, TP = confusion.ravel()
recall_cardiomegaly = TP / (TP + FN) if (TP + FN) > 0 else 0
recall_no_finding = TN / (TN + FP) if (TN + FP) > 0 else 0
specificity_cardiomegaly = TN / (TN + FP) if (TN + FP) > 0 else 0
specificity_no_finding = TP / (TP + FN) if (TP + FN) > 0 else 0
balanced_acc = balanced_accuracy_score(y_true, y_pred)

fpr0, tpr0, _ = roc_curve(y_true, 1 - y_pred_probs)
auc_cardiomegaly = auc(fpr0, tpr0)
fpr1, tpr1, _ = roc_curve(y_true, y_pred_probs)
auc_no_finding = auc(fpr1, tpr1)

print("\n=== Extended Metrics ===")
print(f"Balanced Accuracy: {balanced_acc:.4f}")
print(f"Sensitivity (Cardiomegaly): {recall_cardiomegaly:.4f}")
print(f"Specificity (Cardiomegaly): {specificity_cardiomegaly:.4f}")
print(f"Sensitivity (No Finding): {recall_no_finding:.4f}")
print(f"Specificity (No Finding): {specificity_no_finding:.4f}")
print(f"ROC AUC (Cardiomegaly): {auc_cardiomegaly:.4f}")
print(f"ROC AUC (No Finding): {auc_no_finding:.4f}")

label_map = {0: 'Cardiomegaly', 1: 'No Finding'}
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=list(label_map.values())))

plt.figure()
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc_score:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (Overall)')
plt.legend(loc="lower right")
plt.show()

plt.figure()
plt.plot(fpr0, tpr0, label=f'ROC Cardiomegaly (AUC = {auc_cardiomegaly:.2f})')
plt.plot(fpr1, tpr1, label=f'ROC No Finding (AUC = {auc_no_finding:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves per Class')
plt.legend(loc='lower right')
plt.show()

plt.figure(figsize=(6, 5))
sns.heatmap(
    confusion, annot=True, fmt='d', cmap='Blues',
    xticklabels=['Cardiomegaly', 'No Finding'],
    yticklabels=['Cardiomegaly', 'No Finding']
)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()
