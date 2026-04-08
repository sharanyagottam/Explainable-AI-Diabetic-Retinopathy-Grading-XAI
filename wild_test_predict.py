import os
import numpy as np
import pandas as pd
import tensorflow as tf
import cv2
from sklearn.metrics import classification_report, confusion_matrix

# ===============================
# PATHS
# ===============================
model_path = r"C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\best_model.h5"
wild_folder = r"C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\wild_images"
csv_path = r"C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\wild_results\wild_selected_images.csv"
output_csv = r"C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\wild_results\wild_predictions.csv"

# ===============================
# LOAD MODEL
# ===============================
model = tf.keras.models.load_model(model_path)
print("✅ Model loaded successfully")

# ===============================
# LOAD CSV (contains true labels)
# ===============================
df = pd.read_csv(csv_path)

# ===============================
# IMAGE PREPROCESS FUNCTION
# ===============================
def preprocess_image(img_path, img_size=300):
    img = cv2.imread(img_path)

    if img is None:
        return None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Convert to grayscale for cropping black borders
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Threshold to remove black borders
    _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(thresh)
    x, y, w, h = cv2.boundingRect(coords)
    img = img[y:y+h, x:x+w]

    # Resize
    img = cv2.resize(img, (img_size, img_size))

    # CLAHE contrast enhancement
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    lab = cv2.merge((l,a,b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    img = img / 255.0
    return img



# ===============================
# PREDICTION LOOP
# ===============================
y_true = []
y_pred = []

for idx, row in df.iterrows():
    img_name = row["Image name"]
    true_label = row["Retinopathy grade"]

    img_path = os.path.join(wild_folder, img_name)

    img = preprocess_image(img_path)
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img, verbose=0)
    pred_class = np.argmax(pred)

    y_true.append(true_label)
    y_pred.append(pred_class)

    print(f"{img_name} | True: {true_label} | Pred: {pred_class}")

# ===============================
# SAVE RESULTS CSV
# ===============================
df["Predicted Grade"] = y_pred
df.to_csv(output_csv, index=False)

print("\n✅ Predictions saved to:", output_csv)

# ===============================
# METRICS
# ===============================
print("\n📌 Confusion Matrix:\n", confusion_matrix(y_true, y_pred))

print("\n📌 Classification Report:\n")
print(classification_report(y_true, y_pred))
