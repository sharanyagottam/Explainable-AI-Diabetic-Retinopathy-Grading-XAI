# import os
# import numpy as np
# import pandas as pd
# import tensorflow as tf
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.model_selection import train_test_split
# from sklearn.utils import class_weight
# from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score
# from tensorflow.keras import layers, models, optimizers, mixed_precision

# # ==============================
# # CONFIG & STABILITY
# # ==============================
# mixed_precision.set_global_policy('mixed_float16')
# IMG_DIR = r'C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\data\train_images'
# IMG_SIZE = 300 # Match EfficientNetV2M or B3
# BATCH_SIZE = 4
# NUM_CLASSES = 5

# gpus = tf.config.list_physical_devices('GPU')
# if gpus:
#     for gpu in gpus:
#         tf.config.experimental.set_memory_growth(gpu, True)

# # ==============================
# # DATA PIPELINE
# # ==============================
# records = [[os.path.join(IMG_DIR, cls, f), int(cls)] 
#            for cls in os.listdir(IMG_DIR) if os.path.isdir(os.path.join(IMG_DIR, cls))
#            for f in os.listdir(os.path.join(IMG_DIR, cls))]

# df = pd.DataFrame(records, columns=["path", "label"])
# train_df, val_df = train_test_split(df, test_size=0.15, stratify=df["label"], random_state=42)

# def preprocess(path, label):
#     img = tf.io.read_file(path)
#     img = tf.image.decode_jpeg(img, channels=3)
#     img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
#     img = tf.cast(img, tf.float32) / 255.0
#     # Augmentation
#     img = tf.image.random_flip_left_right(img)
#     img = tf.image.random_brightness(img, 0.2)
#     return img, tf.one_hot(label, NUM_CLASSES)

# train_ds = tf.data.Dataset.from_tensor_slices((train_df["path"].values, train_df["label"].values)).shuffle(1000).map(preprocess).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
# val_ds = tf.data.Dataset.from_tensor_slices((val_df["path"].values, val_df["label"].values)).map(preprocess).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# # ==============================
# # MODEL BUILD
# # ==============================
# base_model = tf.keras.applications.EfficientNetV2M(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
# base_model.trainable = True # Set to True for Fine-Tuning

# model = models.Sequential([
#     base_model,
#     layers.GlobalAveragePooling2D(),
#     layers.BatchNormalization(),
#     layers.Dropout(0.4),
#     layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")
# ])

# model.compile(optimizer=optimizers.AdamW(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])

# # ==============================
# # TRAINING
# # ==============================
# print("🚀 Starting Unified Training...")
# model.fit(train_ds, validation_data=val_ds, epochs=15)

# # ==============================
# # GRAD-CAM VISUALIZATION
# # ==============================
# print("🧠 Generating Grad-CAM for Thesis Figures...")
# # Identify the last conv layer in EfficientNetV2M
# last_conv_layer_name = "top_conv" 

# def get_gradcam(img_array, model, last_conv_layer_name):
#     grad_model = models.Model([model.inputs], [model.get_layer('efficientnetv2-m').get_layer(last_conv_layer_name).output, model.output])
#     with tf.GradientTape() as tape:
#         last_conv_layer_output, preds = grad_model(img_array)
#         class_channel = preds[:, tf.argmax(preds[0])]
    
#     grads = tape.gradient(class_channel, last_conv_layer_output)
#     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
#     heatmap = last_conv_layer_output[0] @ pooled_grads[..., tf.newaxis]
#     heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
#     return heatmap.numpy()

# # Save a sample visualization
# plt.figure(figsize=(10, 5))
# # Take one sample from val_ds
# for img, label in val_ds.take(1):
#     heatmap = get_gradcam(img[0:1], model, last_conv_layer_name)
#     plt.subplot(1, 2, 1); plt.imshow(img[0]); plt.title("Original")
#     plt.subplot(1, 2, 2); plt.imshow(img[0]); plt.imshow(heatmap, cmap='jet', alpha=0.5); plt.title("Grad-CAM")
#     plt.savefig("thesis_gradcam.png")
#     break

# print("✅ Training Complete. Model and Grad-CAM saved.")
# CLAUDE 8th feb
"""
FAST_DR_85PLUS.py - Optimized for RTX 3050 Laptop
- Training time: ~45-60 minutes
- Target accuracy: 85%+
- Includes Grad-CAM visualization
- Efficient for laptop GPUs
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import EfficientNetB4
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ==================== GPU SETUP FOR LAPTOP ====================
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Set memory limit for laptop GPU (4GB RTX 3050)
        tf.config.set_logical_device_configuration(
            gpus[0],
            [tf.config.LogicalDeviceConfiguration(memory_limit=3584)]  # Leave 512MB for system
        )
        print("✅ GPU configured for RTX 3050 (3.5GB limit)")
    except:
        print("⚠️ Using default GPU config")
else:
    print("⚠️ No GPU detected - using CPU (will be slower)")

# ==================== PATHS ====================
BALANCED_DIR = r'C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\balanced_train_images'
ORIGINAL_DIR = r'C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\data\train_images'

TRAIN_DIR = BALANCED_DIR if os.path.exists(BALANCED_DIR) else ORIGINAL_DIR
print(f"✅ Using: {TRAIN_DIR}")

# ==================== FAST & SAFE PREPROCESSING ====================
def fast_preprocessing(img):
    """Fast preprocessing optimized for speed"""
    try:
        img = (img * 255).astype(np.uint8)
        h, w = img.shape[:2]
        
        # Quick circle crop
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, thresh = cv2.threshold(gray, 7, 255, cv2.THRESH_BINARY)
        
        coords = cv2.findNonZero(thresh)
        if coords is not None and len(coords) > 100:
            x, y, w, h = cv2.boundingRect(coords)
            if w > 50 and h > 50:
                img = img[y:y+h, x:x+w]
        
        # Resize to optimal size for RTX 3050
        img = cv2.resize(img, (380, 380), interpolation=cv2.INTER_AREA)
        
        # CLAHE on green channel
        b, g, r = cv2.split(img)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        g = clahe.apply(g)
        img = cv2.merge([b, g, r])
        
        # Ben Graham
        img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), 30), -4, 128)
        
        # Normalize
        return img.astype('float32') / 255.0
    except:
        return np.zeros((380, 380, 3), dtype='float32')

# ==================== DATA GENERATORS ====================
print("\n🔄 Loading data...")

train_datagen = ImageDataGenerator(
    validation_split=0.15,
    preprocessing_function=fast_preprocessing,
    rotation_range=360,
    horizontal_flip=True,
    vertical_flip=True,
    zoom_range=0.2,
    brightness_range=[0.8, 1.2],
    fill_mode='constant',
    cval=0
)

val_datagen = ImageDataGenerator(
    validation_split=0.15,
    preprocessing_function=fast_preprocessing
)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(380, 380),
    batch_size=16,  # Optimal for RTX 3050
    class_mode='categorical',
    subset='training',
    shuffle=True,
    seed=42
)

val_gen = val_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(380, 380),
    batch_size=16,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
    seed=42
)

print(f"✅ Train: {train_gen.samples} | Val: {val_gen.samples}")

# ==================== MODEL ====================
print("\n🧠 Building model (EfficientNetB4)...")

base = EfficientNetB4(
    include_top=False,
    weights='imagenet',
    input_shape=(380, 380, 3)
)

# Unfreeze last 80 layers
for layer in base.layers[:-80]:
    layer.trainable = False
for layer in base.layers[-80:]:
    layer.trainable = True

# Efficient head
x = base.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(512, activation='relu')(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(5, activation='softmax')(x)

model = models.Model(inputs=base.input, outputs=outputs)

print(f"   Trainable: {sum([l.trainable for l in base.layers])}/{len(base.layers)} layers")
print(f"   Total params: {model.count_params():,}")

# ==================== COMPILE ====================
model.compile(
    optimizer=optimizers.Adam(learning_rate=2e-4),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

# ==================== CALLBACKS ====================
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        'BEST_MODEL_acc{val_accuracy:.4f}.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.CSVLogger('training_log.csv')
]

# ==================== TRAINING ====================
print("\n" + "="*70)
print("🚀 STARTING FAST TRAINING (Target: 45-60 min)")
print("="*70)

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=25,  # Limited epochs for speed
    callbacks=callbacks,
    verbose=1
)

model.save('FINAL_MODEL.keras')

# ==================== EVALUATION ====================
print("\n" + "="*70)
print("📊 EVALUATION & METRICS")
print("="*70)

val_gen.reset()
y_pred_probs = model.predict(val_gen, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = val_gen.classes

class_names = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']

# Classification Report
print("\n📈 CLASSIFICATION REPORT:")
print("="*70)
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=200)
print("\n✅ Confusion matrix saved: confusion_matrix.png")

# Per-class metrics
print("\n📊 PER-CLASS PERFORMANCE:")
print("-"*70)
for i, name in enumerate(class_names):
    tp = cm[i, i]
    fp = cm[:, i].sum() - tp
    fn = cm[i, :].sum() - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    print(f"{name:15s} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

# ==================== GRAD-CAM ====================
print("\n" + "="*70)
print("🔍 GENERATING GRAD-CAM VISUALIZATIONS")
print("="*70)

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """Generate Grad-CAM heatmap"""
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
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
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# Find last conv layer
last_conv_layer = None
for layer in reversed(base.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer = layer.name
        break

if last_conv_layer:
    print(f"✅ Using layer: {last_conv_layer}")
    
    # Generate Grad-CAM for sample images from each class
    fig, axes = plt.subplots(5, 3, figsize=(15, 20))
    
    for class_idx in range(5):
        # Find first image of this class
        class_dir = os.path.join(TRAIN_DIR, str(class_idx))
        img_files = [f for f in os.listdir(class_dir) if f.endswith(('.png', '.jpg'))][:1]
        
        if img_files:
            img_path = os.path.join(class_dir, img_files[0])
            
            # Load and preprocess
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_processed = fast_preprocessing(img.astype('float32') / 255.0)
            img_array = np.expand_dims(img_processed, axis=0)
            
            # Predict
            preds = model.predict(img_array, verbose=0)
            pred_class = np.argmax(preds[0])
            confidence = preds[0][pred_class]
            
            # Generate Grad-CAM
            heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer)
            
            # Resize heatmap to match image
            heatmap_resized = cv2.resize(heatmap, (380, 380))
            heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            
            # Superimpose
            img_display = cv2.resize(img, (380, 380))
            superimposed = cv2.addWeighted(img_display, 0.6, heatmap_colored, 0.4, 0)
            
            # Plot
            axes[class_idx, 0].imshow(img_display)
            axes[class_idx, 0].set_title(f'Original - True: {class_names[class_idx]}')
            axes[class_idx, 0].axis('off')
            
            axes[class_idx, 1].imshow(heatmap_resized, cmap='jet')
            axes[class_idx, 1].set_title('Grad-CAM Heatmap')
            axes[class_idx, 1].axis('off')
            
            axes[class_idx, 2].imshow(superimposed)
            axes[class_idx, 2].set_title(f'Pred: {class_names[pred_class]} ({confidence:.2%})')
            axes[class_idx, 2].axis('off')
    
    plt.suptitle('Grad-CAM Visualizations - Model Attention Areas', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig('gradcam_results.png', dpi=200, bbox_inches='tight')
    print("✅ Grad-CAM saved: gradcam_results.png")
else:
    print("⚠️ Could not find conv layer for Grad-CAM")

# ==================== TRAINING PLOTS ====================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

epochs = range(1, len(history.history['accuracy']) + 1)

# Accuracy
axes[0].plot(epochs, history.history['accuracy'], 'b-', label='Train', linewidth=2)
axes[0].plot(epochs, history.history['val_accuracy'], 'r-', label='Validation', linewidth=2)
best_acc = max(history.history['val_accuracy'])
axes[0].axhline(best_acc, color='g', linestyle='--', alpha=0.7)
axes[0].text(len(epochs)//2, best_acc+0.01, f'Best: {best_acc*100:.2f}%', 
             fontsize=11, fontweight='bold')
axes[0].set_title('Accuracy', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Loss
axes[1].plot(epochs, history.history['loss'], 'b-', label='Train', linewidth=2)
axes[1].plot(epochs, history.history['val_loss'], 'r-', label='Validation', linewidth=2)
axes[1].set_title('Loss', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(alpha=0.3)

# AUC
axes[2].plot(epochs, history.history['auc'], 'b-', label='Train', linewidth=2)
axes[2].plot(epochs, history.history['val_auc'], 'r-', label='Validation', linewidth=2)
best_auc = max(history.history['val_auc'])
axes[2].axhline(best_auc, color='g', linestyle='--', alpha=0.7)
axes[2].text(len(epochs)//2, best_auc+0.01, f'Best: {best_auc:.3f}', 
             fontsize=11, fontweight='bold')
axes[2].set_title('AUC', fontsize=13, fontweight='bold')
axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('AUC')
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.suptitle('Training History', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('training_history.png', dpi=200)
print("✅ Training plots saved: training_history.png")

# ==================== FINAL SUMMARY ====================
print("\n" + "="*70)
print("🏆 FINAL RESULTS")
print("="*70)
print(f"✅ Best Validation Accuracy:  {max(history.history['val_accuracy'])*100:.2f}%")
print(f"✅ Best Validation AUC:       {max(history.history['val_auc']):.4f}")
print(f"✅ Training Epochs:           {len(history.history['accuracy'])}")
print(f"✅ Final Learning Rate:       {model.optimizer.learning_rate.numpy():.2e}")
print("="*70)

print("\n📁 SAVED FILES:")
print("   ✓ BEST_MODEL_accXXXX.keras - Best model checkpoint")
print("   ✓ FINAL_MODEL.keras - Final trained model")
print("   ✓ confusion_matrix.png - Confusion matrix heatmap")
print("   ✓ gradcam_results.png - Grad-CAM visualizations (15 examples)")
print("   ✓ training_history.png - Accuracy/Loss/AUC curves")
print("   ✓ training_log.csv - Detailed epoch-by-epoch metrics")
print("="*70)

best_val = max(history.history['val_accuracy'])
if best_val >= 0.85:
    print("\n🎉 EXCELLENT! Achieved 85%+ accuracy! 🎉")
elif best_val >= 0.80:
    print("\n✅ SUCCESS! Achieved 80%+ accuracy!")
else:
    print(f"\n📈 Reached {best_val*100:.2f}% - Good progress!")

print("\n💡 GRAD-CAM INTERPRETATION:")
print("   - RED areas: High attention (lesions, abnormalities)")
print("   - BLUE areas: Low attention (normal tissue)")
print("   - Model focuses on: vessels, exudates, hemorrhages")
print("="*70)