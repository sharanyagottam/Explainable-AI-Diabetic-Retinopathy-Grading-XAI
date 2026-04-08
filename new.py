import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras import layers, models


# =========================
# CONFIG
# =========================
PROJECT_DIR = r"C:\Users\shara\OneDrive\Documents\Desktop\DR_Project"
CSV_PATH = os.path.join(PROJECT_DIR, "balanced_data.csv")
IMAGE_ROOT = os.path.join(PROJECT_DIR, "balanced_train_images")

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15

MODEL_SAVE = "DR_FAST_MODEL.keras"
GRADCAM_DIR = "gradcam_results"
os.makedirs(GRADCAM_DIR, exist_ok=True)

print("✅ Using CSV:", CSV_PATH)
print("✅ Image root:", IMAGE_ROOT)


# =========================
# LOAD CSV
# =========================
df = pd.read_csv(CSV_PATH)

print("CSV Columns:", df.columns)

# Your CSV columns are: split, class, filename
# Build full path
df["filepath"] = df.apply(lambda row: os.path.join(IMAGE_ROOT, str(row["class"]), row["filename"]), axis=1)

# Convert class to string (needed for flow_from_dataframe categorical mode)
df["class"] = df["class"].astype(str)

# Remove missing files
df = df[df["filepath"].apply(os.path.exists)].copy()
print("✅ Total valid images:", len(df))


# =========================
# TRAIN VAL SPLIT
# =========================
train_df, val_df = train_test_split(
    df,
    test_size=0.10,
    stratify=df["class"],
    random_state=42
)

print("Train size:", len(train_df))
print("Val size:", len(val_df))


# =========================
# DATA GENERATORS
# =========================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_gen = train_datagen.flow_from_dataframe(
    train_df,
    x_col="filepath",
    y_col="class",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

val_gen = val_datagen.flow_from_dataframe(
    val_df,
    x_col="filepath",
    y_col="class",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

NUM_CLASSES = len(train_gen.class_indices)
print("✅ Classes:", train_gen.class_indices)


# =========================
# MODEL (FAST + STRONG)
# =========================
base = EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base.trainable = False  # first train only head

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base(inputs, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)

x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# =========================
# CALLBACKS
# =========================
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "best_model.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        verbose=1
    )
]


# =========================
# TRAIN HEAD
# =========================
print("\n🚀 Training (Stage 1: Head only)...")

history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)


# =========================
# FINE TUNE LAST LAYERS
# =========================
print("\n🔥 Fine-tuning last layers...")

base.trainable = True

for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10,
    callbacks=callbacks,
    verbose=1
)

model.save(MODEL_SAVE)
print("✅ Model saved as:", MODEL_SAVE)


# =========================
# EVALUATION
# =========================
print("\n📌 Evaluating...")

val_gen.reset()
pred_probs = model.predict(val_gen, verbose=1)
pred_labels = np.argmax(pred_probs, axis=1)

true_labels = val_gen.classes
class_names = list(val_gen.class_indices.keys())

print("\n✅ CLASSIFICATION REPORT (0-4):\n")
print(classification_report(true_labels, pred_labels, target_names=class_names, digits=4))

cm = confusion_matrix(true_labels, pred_labels)

plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix")
plt.colorbar()

tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names)
plt.yticks(tick_marks, class_names)

for i in range(len(class_names)):
    for j in range(len(class_names)):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=200)
print("✅ Confusion matrix saved: confusion_matrix.png")


# =========================
# GRADCAM
# =========================
print("\n🎯 Generating GradCAM images...")

def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_array)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_output)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]

    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()


# find last conv layer automatically
last_conv_layer = None
for layer in reversed(model.layers):
    if "conv" in layer.name and len(layer.output_shape) == 4:
        last_conv_layer = layer.name
        break

if last_conv_layer is None:
    last_conv_layer = "top_conv"  # EfficientNet fallback

print("✅ Using last conv layer:", last_conv_layer)

# Take some validation samples
sample_paths = val_df["filepath"].values[:15]

for idx, img_path in enumerate(sample_paths):
    img = cv2.imread(img_path)
    if img is None:
        continue

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))

    img_array = np.expand_dims(img_resized.astype(np.float32), axis=0)
    img_array = preprocess_input(img_array)

    heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer)

    heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)

    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed = cv2.addWeighted(cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR), 0.6, heatmap_color, 0.4, 0)

    save_path = os.path.join(GRADCAM_DIR, f"gradcam_{idx}.png")
    cv2.imwrite(save_path, superimposed)

print(f"✅ GradCAM saved in folder: {GRADCAM_DIR}")
print("🎉 DONE!")
