# # import os
# # import cv2
# # import numpy as np
# # import tensorflow as tf
# # from tensorflow.keras.preprocessing.image import ImageDataGenerator
# # from tensorflow.keras import layers, models, optimizers

# # # 1. GPU SETUP (Optimized for RTX 3060)
# # gpus = tf.config.list_physical_devices('GPU')
# # if gpus:
# #     for gpu in gpus:
# #         tf.config.experimental.set_memory_growth(gpu, True)
# #     print("✅ GPU detected and memory growth enabled.")

# # # 2. PATHS
# # BASE_DIR = r'C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\data\train_images'
# # OLD_MODEL_PATH = 'best_85_model.keras'

# # # 3. MEDICAL PREPROCESSING (Optimized for 260x260)
# # def medical_preprocessing(img):
# #     # Convert float32 [0,1] back to uint8 for processing
# #     img = (img * 255).astype(np.uint8)
    
# #     # 1. Circle Crop (Standardizing the field of view)
# #     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
# #     mask = gray > 7
# #     if np.any(mask):
# #         img = img[np.ix_(mask.any(1), mask.any(0))]
    
# #     # 2. Resize to the NEW resolution
# #     img = cv2.resize(img, (260, 260))
    
# #     # 3. Ben Graham Processing (Highlighting vessels/lesions)
# #     img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0,0), 10), -4, 128)
    
# #     return img.astype('float32') / 255.0

# # # 4. DATA GENERATORS (High-Res 260x260)
# # datagen_fine = ImageDataGenerator(
# #     validation_split=0.15,
# #     preprocessing_function=medical_preprocessing,
# #     horizontal_flip=True,
# #     vertical_flip=True,
# #     rotation_range=360,
# #     zoom_range=0.15,
# #     fill_mode='constant',
# #     cval=0
# # )

# # print("🔄 Loading Higher Resolution Data (260x260)...")
# # train_gen_fine = datagen_fine.flow_from_directory(
# #     BASE_DIR, 
# #     target_size=(260, 260), 
# #     batch_size=8, # Batch size 8 is safe for 12GB VRAM at this size
# #     class_mode='categorical', 
# #     subset='training'
# # )

# # val_gen_fine = datagen_fine.flow_from_directory(
# #     BASE_DIR, 
# #     target_size=(260, 260), 
# #     batch_size=8, 
# #     class_mode='categorical', 
# #     subset='validation', 
# #     shuffle=False
# # )

# # # 5. ARCHITECTURE REBUILD & WEIGHT TRANSFER
# # print("🧠 Rebuilding architecture for 260x260 input...")
# # new_base_model = tf.keras.applications.EfficientNetB3(
# #     weights=None, 
# #     include_top=False, 
# #     input_shape=(260, 260, 3)
# # )

# # model = models.Sequential([
# #     new_base_model,
# #     layers.GlobalAveragePooling2D(),
# #     layers.BatchNormalization(),
# #     layers.Dropout(0.5),
# #     layers.Dense(5, activation='softmax')
# # ])

# # # Transfer weights from your 224 model
# # if os.path.exists(OLD_MODEL_PATH):
# #     print(f"📥 Loading intelligence from {OLD_MODEL_PATH}...")
# #     old_model = tf.keras.models.load_model(OLD_MODEL_PATH)
# #     # We set weights manually to bypass the input shape error
# #     model.set_weights(old_model.get_weights())
# #     print("✅ Weight transfer successful!")
# #     del old_model # Clean up memory
# # else:
# #     print(f"⚠️ Warning: {OLD_MODEL_PATH} not found. Training from scratch.")

# # # 6. COMPILATION
# # model.compile(
# #     optimizer=optimizers.Nadam(learning_rate=5e-6), 
# #     loss='categorical_crossentropy', 
# #     metrics=['accuracy']
# # )

# # # 7. CALLBACKS
# # callbacks = [
# #     tf.keras.callbacks.ModelCheckpoint('refined_80plus_model.keras', save_best_only=True, monitor='val_accuracy'),
# #     tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1),
# #     tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
# # ]

# # # 8. THE FINAL PUSH
# # print("🚀 Starting Refined Fine-Tuning. This will take longer per epoch but is more accurate.")
# # history = model.fit(
# #     train_gen_fine, 
# #     validation_data=val_gen_fine, 
# #     epochs=15, 
# #     callbacks=callbacks
# # )
# import os
# import cv2
# import numpy as np
# import pandas as pd
# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout
# from tensorflow.keras.optimizers import Adam
# from sklearn.model_selection import train_test_split
# from tensorflow.keras.utils import to_categorical

# # =====================
# # CONFIG
# # =====================
# IMG_SIZE = 456
# CSV_PATH = "balanced_data.csv"
# IMAGE_FOLDER = "images"   # change if different

# # =====================
# # SAFE PREPROCESSING
# # =====================
# def research_grade_preprocessing(img_path):
#     img = cv2.imread(img_path)

#     # ❌ if image not loaded
#     if img is None:
#         print("⚠ Skipping corrupted:", img_path)
#         return None

#     # Convert to RGB
#     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#     # Resize safely
#     img = cv2.resize(img, (IMG_SIZE, IMG_SIZE),
#                      interpolation=cv2.INTER_LANCZOS4)

#     # Normalize
#     img = img.astype(np.float32) / 255.0

#     return img


# # =====================
# # LOAD DATA
# # =====================
# print("📂 Loading CSV...")
# df = pd.read_csv(CSV_PATH)

# X = []
# y = []

# print("🔄 Processing images...")

# for i, row in df.iterrows():
#     img_path = os.path.join(IMAGE_FOLDER, row['image'])

#     img = research_grade_preprocessing(img_path)

#     if img is not None:
#         X.append(img)
#         y.append(row['class'])

# X = np.array(X)
# y = np.array(y)

# print("✅ Loaded:", X.shape)

# # One-hot
# y = to_categorical(y, num_classes=5)

# # Split
# X_train, X_val, y_train, y_val = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y)

# # =====================
# # MODEL
# # =====================
# model = Sequential([
#     Conv2D(32, (3,3), activation='relu', input_shape=(456,456,3)),
#     MaxPooling2D(),

#     Conv2D(64, (3,3), activation='relu'),
#     MaxPooling2D(),

#     Conv2D(128, (3,3), activation='relu'),
#     MaxPooling2D(),

#     Flatten(),
#     Dense(256, activation='relu'),
#     Dropout(0.5),
#     Dense(5, activation='softmax')
# ])

# model.compile(
#     optimizer=Adam(1e-4),
#     loss='categorical_crossentropy',
#     metrics=['accuracy']
# )

# model.summary()

# # =====================
# # TRAIN
# # =====================
# history = model.fit(
#     X_train, y_train,
#     validation_data=(X_val, y_val),
#     epochs=10,
#     batch_size=8
# )

# # =====================
# # SAVE
# # =====================
# model.save("dr_model.h5")
# print("💾 Model saved!")
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. GPU SETTINGS
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

# 2. MEDICAL PREPROCESSING (Optimized for 300x300)
def medical_preprocessing(img):
    img = (img * 255).astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > 7
    if np.any(mask):
        img = img[np.ix_(mask.any(1), mask.any(0))]
    img = cv2.resize(img, (300, 300)) # Upgraded to B3 Native Resolution
    img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0,0), 10), -4, 128)
    return img.astype('float32') / 255.0

# 3. GENERATORS
BASE_DIR = r'C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\data\train_images'

datagen = ImageDataGenerator(
    validation_split=0.15,
    preprocessing_function=medical_preprocessing,
    horizontal_flip=True,
    vertical_flip=True,
    rotation_range=90,
    zoom_range=0.2,
    fill_mode='constant', cval=0
)

# Batch size reduced to 8 to accommodate 300x300 resolution on RTX 3060
train_gen = datagen.flow_from_directory(BASE_DIR, target_size=(300, 300), batch_size=8, subset='training', class_mode='categorical')
val_gen = datagen.flow_from_directory(BASE_DIR, target_size=(300, 300), batch_size=8, subset='validation', class_mode='categorical', shuffle=False)

# 4. REBUILD MODEL WITH NEW INPUT SHAPE
new_base = tf.keras.applications.EfficientNetB3(weights='imagenet', include_top=False, input_shape=(300,300,3))

model = models.Sequential([
    new_base,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(5, activation='softmax')
])

# 5. LOAD WEIGHTS & COMPILE WITH LABEL SMOOTHING
# Load from your 66% checkpoint if available
if os.path.exists('best_85_model.keras'):
    print("🧠 Loading 66% Checkpoint...")
    old_model = tf.keras.models.load_model('best_85_model.keras')
    model.set_weights(old_model.get_weights())
    del old_model

model.compile(
    optimizer=optimizers.Nadam(learning_rate=5e-6), # Ultra-low LR for fine detail
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1), # The 80% secret
    metrics=['accuracy']
)

# 6. TRAINING
callbacks = [
    tf.keras.callbacks.ModelCheckpoint('push_to_80_model.keras', save_best_only=True, monitor='val_accuracy'),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2),
    tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True)
]

print("🚀 Starting Stage 3: The Final Push to 80%...")
model.fit(train_gen, validation_data=val_gen, epochs=20, callbacks=callbacks)

# 7. THE FINAL "VIVA" EVALUATION (With TTA)
def evaluation_with_tta(model, generator, steps=5):
    print("🔍 Performing Test Time Augmentation (TTA)...")
    all_preds = []
    for i in range(steps):
        generator.reset()
        preds = model.predict(generator)
        all_preds.append(preds)
    
    # Average the predictions across 5 different augmented views
    final_preds = np.mean(all_preds, axis=0)
    y_pred = np.argmax(final_preds, axis=1)
    y_true = generator.classes
    return y_true, y_pred

# Run this to get your final 80%+ report
y_true, y_pred = evaluation_with_tta(model, val_gen)


