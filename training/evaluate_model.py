import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------------- LOAD MODEL ----------------
model = load_model(r"E:/MediScan-Analyst/models/chest_model.h5")

# ---------------- DATA GENERATOR ----------------
datagen = ImageDataGenerator(rescale=1./255)

test_generator = datagen.flow_from_directory(
    "../datasets/chest/test",   # ✅ FIXED PATH
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

# ---------------- PREDICTIONS ----------------
y_pred = model.predict(test_generator)
y_pred_class = (y_pred > 0.5).astype(int)
y_true = test_generator.classes

# ---------------- CONFUSION MATRIX ----------------
cm = confusion_matrix(y_true, y_pred_class)

plt.figure(figsize=(5,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig("../static/confusion_matrix.png")  # save properly
plt.close()

# ---------------- ROC CURVE ----------------
fpr, tpr, _ = roc_curve(y_true, y_pred)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.savefig("../static/roc_curve.png")  # save properly
plt.close()

print("Evaluation Complete")