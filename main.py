# # # # # # main.py
# # # # # import os
# # # # # import shutil
# # # # # import pandas as pd
# # # # # import numpy as np
# # # # # import tensorflow as tf
# # # # # from tensorflow.keras.preprocessing.image import ImageDataGenerator
# # # # # from tensorflow.keras.applications import EfficientNetB0
# # # # # from tensorflow.keras.models import Sequential
# # # # # from tensorflow.keras.layers import Dense, Dropout, Flatten, GlobalAveragePooling2D
# # # # # from tensorflow.keras.optimizers import Adam

# # # # # # ------------------------
# # # # # # Step 1: Organize images by class folders
# # # # # # ------------------------
# # # # # df = pd.read_csv("train.csv")
# # # # # train_dir = "data/train_images"

# # # # # for _, row in df.iterrows():
# # # # #     img_id = row['id_code']
# # # # #     label = str(row['diagnosis'])  # Folder name = class label
# # # # #     src = f"{train_dir}/{img_id}.png"
# # # # #     dst_dir = f"{train_dir}/{label}"
# # # # #     os.makedirs(dst_dir, exist_ok=True)
# # # # #     dst = f"{dst_dir}/{img_id}.png"
# # # # #     if os.path.exists(src):
# # # # #         shutil.move(src, dst)

# # # # # # ------------------------
# # # # # # Step 2: ImageDataGenerator with augmentation + validation split
# # # # # # ------------------------
# # # # # train_datagen = ImageDataGenerator(
# # # # #     rescale=1./255,
# # # # #     rotation_range=20,
# # # # #     width_shift_range=0.1,
# # # # #     height_shift_range=0.1,
# # # # #     zoom_range=0.2,
# # # # #     horizontal_flip=True,
# # # # #     fill_mode='nearest',
# # # # #     validation_split=0.2  # 20% validation
# # # # # )

# # # # # train_gen = train_datagen.flow_from_directory(
# # # # #     train_dir,
# # # # #     target_size=(224, 224),
# # # # #     batch_size=16,
# # # # #     class_mode='categorical',
# # # # #     subset='training',
# # # # #     shuffle=True,
# # # # #     seed=42
# # # # # )

# # # # # val_gen = train_datagen.flow_from_directory(
# # # # #     train_dir,
# # # # #     target_size=(224, 224),
# # # # #     batch_size=16,
# # # # #     class_mode='categorical',
# # # # #     subset='validation',
# # # # #     shuffle=False,
# # # # #     seed=42
# # # # # )

# # # # # # ------------------------
# # # # # # Step 3: Build EfficientNetB0 model
# # # # # # ------------------------
# # # # # base_model = EfficientNetB0(
# # # # #     include_top=False,
# # # # #     input_shape=(224, 224, 3),
# # # # #     weights='imagenet'
# # # # # )
# # # # # base_model.trainable = False  # Freeze base for transfer learning

# # # # # model = Sequential([
# # # # #     base_model,
# # # # #     GlobalAveragePooling2D(),
# # # # #     Dense(128, activation='relu'),
# # # # #     Dropout(0.5),
# # # # #     Dense(5, activation='softmax')  # 5 classes
# # # # # ])

# # # # # model.compile(
# # # # #     optimizer=Adam(learning_rate=1e-4),
# # # # #     loss='categorical_crossentropy',
# # # # #     metrics=['accuracy']
# # # # # )

# # # # # model.summary()

# # # # # # ------------------------
# # # # # # Step 4: Train the model
# # # # # # ------------------------
# # # # # epochs = 10
# # # # # history = model.fit(
# # # # #     train_gen,
# # # # #     validation_data=val_gen,
# # # # #     epochs=epochs
# # # # # )

# # # # # # ------------------------
# # # # # # Step 5: Save the trained model
# # # # # # ------------------------
# # # # # model.save("efficientnetb0_dr_model.h5")
# # # # # print("Model saved as efficientnetb0_dr_model.h5")
# # # # import tensorflow as tf
# # # # from tensorflow.keras.preprocessing.image import ImageDataGenerator
# # # # from tensorflow.keras.applications import EfficientNetB3
# # # # from tensorflow.keras.models import Model
# # # # from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
# # # # from tensorflow.keras.optimizers import Adam
# # # # from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint

# # # # # ----------------------
# # # # # Paths
# # # # # ----------------------
# # # # train_dir = "data/train_images"  # your 5 folders: 0,1,2,3,4
# # # # img_size = (300, 300)  # EfficientNetB3 recommended input
# # # # batch_size = 16
# # # # num_classes = 5

# # # # # ----------------------
# # # # # Data Augmentation
# # # # # ----------------------
# # # # train_datagen = ImageDataGenerator(
# # # #     rescale=1./255,
# # # #     rotation_range=25,
# # # #     width_shift_range=0.15,
# # # #     height_shift_range=0.15,
# # # #     zoom_range=0.2,
# # # #     horizontal_flip=True,
# # # #     vertical_flip=True,
# # # #     brightness_range=[0.7,1.3],
# # # #     fill_mode='nearest',
# # # #     validation_split=0.2  # 20% for validation
# # # # )

# # # # train_gen = train_datagen.flow_from_directory(
# # # #     train_dir,
# # # #     target_size=img_size,
# # # #     batch_size=batch_size,
# # # #     class_mode='categorical',
# # # #     subset='training',
# # # #     shuffle=True,
# # # #     seed=42
# # # # )

# # # # val_gen = train_datagen.flow_from_directory(
# # # #     train_dir,
# # # #     target_size=img_size,
# # # #     batch_size=batch_size,
# # # #     class_mode='categorical',
# # # #     subset='validation',
# # # #     shuffle=False,
# # # #     seed=42
# # # # )

# # # # # ----------------------
# # # # # Model
# # # # # ----------------------
# # # # base_model = EfficientNetB3(
# # # #     include_top=False,
# # # #     input_shape=(*img_size, 3),
# # # #     weights='imagenet'
# # # # )

# # # # # Freeze base layers first
# # # # base_model.trainable = False

# # # # inputs = Input(shape=(*img_size, 3))
# # # # x = base_model(inputs, training=False)
# # # # x = GlobalAveragePooling2D()(x)
# # # # x = Dense(256, activation='relu')(x)
# # # # x = Dropout(0.4)(x)
# # # # outputs = Dense(num_classes, activation='softmax')(x)
# # # # model = Model(inputs, outputs)

# # # # # Compile
# # # # model.compile(
# # # #     optimizer=Adam(learning_rate=1e-3),
# # # #     loss='categorical_crossentropy',
# # # #     metrics=['accuracy']
# # # # )

# # # # # Callbacks
# # # # checkpoint = ModelCheckpoint("best_model.h5", monitor="val_accuracy", save_best_only=True, verbose=1)
# # # # reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
# # # # early_stop = EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True, verbose=1)

# # # # # ----------------------
# # # # # Train frozen base first
# # # # # ----------------------
# # # # history = model.fit(
# # # #     train_gen,
# # # #     validation_data=val_gen,
# # # #     epochs=10,
# # # #     callbacks=[checkpoint, reduce_lr, early_stop],
# # # #     verbose=1
# # # # )

# # # # # ----------------------
# # # # # Fine-tune last layers
# # # # # ----------------------
# # # # base_model.trainable = True
# # # # for layer in base_model.layers[:-50]:
# # # #     layer.trainable = False  # freeze first layers, unfreeze last 50

# # # # model.compile(
# # # #     optimizer=Adam(learning_rate=1e-4),
# # # #     loss='categorical_crossentropy',
# # # #     metrics=['accuracy']
# # # # )

# # # # history_ft = model.fit(
# # # #     train_gen,
# # # #     validation_data=val_gen,
# # # #     epochs=15,
# # # #     callbacks=[checkpoint, reduce_lr, early_stop],
# # # #     verbose=1
# # # # )

# # # # # ----------------------
# # # # # Evaluate
# # # # # ----------------------
# # # # val_loss, val_acc = model.evaluate(val_gen)
# # # # print("Validation Accuracy:", val_acc)
# # # import tensorflow as tf
# # # from tensorflow.keras.preprocessing.image import ImageDataGenerator
# # # from tensorflow.keras.applications import EfficientNetB3
# # # from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
# # # from tensorflow.keras.models import Model
# # # from tensorflow.keras.optimizers import Adam
# # # from sklearn.utils.class_weight import compute_class_weight
# # # import numpy as np
# # # import os

# # # IMG_SIZE = 300
# # # BATCH = 16
# # # EPOCHS = 25
# # # NUM_CLASSES = 5

# # # # ================== DATA ==================

# # # train_gen = ImageDataGenerator(
# # #     rescale=1./255,
# # #     rotation_range=25,
# # #     zoom_range=0.25,
# # #     width_shift_range=0.1,
# # #     height_shift_range=0.1,
# # #     brightness_range=[0.8,1.2],
# # #     horizontal_flip=True,
# # #     validation_split=0.2
# # # )

# # # train_data = train_gen.flow_from_directory(
# # #     "data/train_images",
# # #     target_size=(IMG_SIZE,IMG_SIZE),
# # #     batch_size=BATCH,
# # #     class_mode='categorical',
# # #     subset='training',
# # #     shuffle=True
# # # )

# # # val_data = train_gen.flow_from_directory(
# # #     "data/train_images",
# # #     target_size=(IMG_SIZE,IMG_SIZE),
# # #     batch_size=BATCH,
# # #     class_mode='categorical',
# # #     subset='validation',
# # #     shuffle=False
# # # )

# # # # ================= CLASS WEIGHTS =================

# # # labels = train_data.classes
# # # class_weights = compute_class_weight(
# # #     class_weight='balanced',
# # #     classes=np.unique(labels),
# # #     y=labels
# # # )

# # # class_weights = dict(enumerate(class_weights))
# # # print("\nClass weights:", class_weights)

# # # # ================= MODEL =================

# # # base = EfficientNetB3(
# # #     weights="imagenet",
# # #     include_top=False,
# # #     input_shape=(IMG_SIZE,IMG_SIZE,3)
# # # )

# # # base.trainable = False

# # # x = base.output
# # # x = GlobalAveragePooling2D()(x)
# # # x = Dense(256, activation="relu")(x)
# # # x = Dropout(0.5)(x)
# # # out = Dense(NUM_CLASSES, activation="softmax")(x)

# # # model = Model(base.input, out)

# # # # ================= LOSS =================

# # # def focal_loss(gamma=2., alpha=.25):
# # #     def loss(y_true, y_pred):
# # #         y_pred = tf.clip_by_value(y_pred,1e-7,1-1e-7)
# # #         ce = -y_true * tf.math.log(y_pred)
# # #         fl = alpha * tf.pow(1-y_pred,gamma) * ce
# # #         return tf.reduce_mean(tf.reduce_sum(fl,axis=1))
# # #     return loss

# # # model.compile(
# # #     optimizer=Adam(1e-3),
# # #     loss=focal_loss(),
# # #     metrics=["accuracy"]
# # # )

# # # model.summary()

# # # # ================= CALLBACKS =================

# # # cb = [
# # #     tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
# # #     tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.3),
# # #     tf.keras.callbacks.ModelCheckpoint("best_model.h5", save_best_only=True)
# # # ]

# # # # ================= TRAIN =================

# # # history = model.fit(
# # #     train_data,
# # #     validation_data=val_data,
# # #     epochs=EPOCHS,
# # #     class_weight=class_weights,
# # #     callbacks=cb
# # # )

# # # # ================= FINE TUNING =================

# # # print("\nUNFREEZING TOP LAYERS...\n")

# # # base.trainable = True

# # # for layer in base.layers[:-120]:
# # #     layer.trainable = False

# # # model.compile(
# # #     optimizer=Adam(1e-4),
# # #     loss=focal_loss(),
# # #     metrics=["accuracy"]
# # # )

# # # history2 = model.fit(
# # #     train_data,
# # #     validation_data=val_data,
# # #     epochs=10,
# # #     class_weight=class_weights,
# # #     callbacks=cb
# # # )

# # # model.save("final_model.h5")
# # # print("\nMODEL SAVED")
# # import os
# # import pandas as pd
# # import numpy as np
# # import tensorflow as tf
# # from sklearn.model_selection import train_test_split
# # from sklearn.utils.class_weight import compute_class_weight
# # from tensorflow.keras.applications import EfficientNetB3
# # from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
# # from tensorflow.keras.models import Model
# # from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# # # ===============================
# # # CONFIG
# # # ===============================
# # CSV_PATH = "balanced_data.csv"
# # IMG_DIR = "data/train_images"   # contains folders: 0,1,2,3,4
# # IMG_SIZE = 300
# # BATCH_SIZE = 16
# # EPOCHS_TOP = 10     # train top layers first
# # EPOCHS_FINE = 10    # fine-tune backbone

# # NUM_CLASSES = 5

# # # ===============================
# # # LOAD CSV
# # # ===============================
# # df = pd.read_csv(CSV_PATH)
# # df["img_path"] = df.apply(lambda x: os.path.join(IMG_DIR, str(x["class"]), x["filename"]), axis=1)

# # # ===============================
# # # TRAIN-VAL SPLIT
# # # ===============================
# # train_df, val_df = train_test_split(
# #     df,
# #     test_size=0.2,
# #     stratify=df["class"],
# #     random_state=42
# # )
# # print("Train:", train_df.shape, "Val:", val_df.shape)

# # # ===============================
# # # CLASS WEIGHTS
# # # ===============================
# # classes = np.arange(NUM_CLASSES)
# # labels = train_df["class"].values
# # class_weights_values = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
# # class_weights = dict(zip(classes, class_weights_values))
# # print("Class weights:", class_weights)

# # # ===============================
# # # DATA LOADER + AUGMENTATION
# # # ===============================
# # def decode_img(path, label):
# #     img = tf.io.read_file(path)
# #     img = tf.image.decode_image(img, channels=3)  # handles jpg/png automatically
# #     img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
# #     img = tf.cast(img, tf.float32) / 255.0
# #     return img, tf.one_hot(label, NUM_CLASSES)

# # # Augmentation only on training
# # def augment(img, label):
# #     img = tf.image.random_flip_left_right(img)
# #     img = tf.image.random_flip_up_down(img)
# #     img = tf.image.random_brightness(img, 0.2)
# #     img = tf.image.random_contrast(img, 0.8, 1.2)
# #     img = tf.image.random_zoom(img, [0.8, 1.0]) if hasattr(tf.image, "random_zoom") else img
# #     return img, label

# # # Training dataset
# # train_ds = tf.data.Dataset.from_tensor_slices(
# #     (train_df["img_path"].values, train_df["class"].values)
# # )
# # train_ds = (
# #     train_ds
# #     .map(decode_img, num_parallel_calls=tf.data.AUTOTUNE)
# #     .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
# #     .shuffle(1024)
# #     .batch(BATCH_SIZE)
# #     .prefetch(tf.data.AUTOTUNE)
# # )

# # # Validation dataset
# # val_ds = tf.data.Dataset.from_tensor_slices(
# #     (val_df["img_path"].values, val_df["class"].values)
# # )
# # val_ds = (
# #     val_ds
# #     .map(decode_img, num_parallel_calls=tf.data.AUTOTUNE)
# #     .batch(BATCH_SIZE)
# #     .prefetch(tf.data.AUTOTUNE)
# # )

# # # ===============================
# # # MODEL - EFFICIENTNETB3
# # # ===============================
# # base_model = EfficientNetB3(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
# # base_model.trainable = False  # Freeze backbone for top-layer training

# # x = base_model.output
# # x = GlobalAveragePooling2D()(x)
# # x = Dense(256, activation="relu")(x)
# # x = Dropout(0.5)(x)
# # output = Dense(NUM_CLASSES, activation="softmax")(x)

# # model = Model(inputs=base_model.input, outputs=output)

# # model.compile(
# #     optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
# #     loss="categorical_crossentropy",
# #     metrics=["accuracy"]
# # )
# # model.summary()

# # # ===============================
# # # CALLBACKS
# # # ===============================
# # callbacks = [
# #     EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
# #     ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.3, min_lr=1e-7, verbose=1),
# #     ModelCheckpoint("best_model.h5", save_best_only=True, monitor="val_accuracy", verbose=1)
# # ]

# # # ===============================
# # # TRAIN TOP LAYERS
# # # ===============================
# # history_top = model.fit(
# #     train_ds,
# #     validation_data=val_ds,
# #     epochs=EPOCHS_TOP,
# #     callbacks=callbacks,
# #     class_weight=class_weights
# # )

# # # ===============================
# # # FINE-TUNE LAST N LAYERS OF BACKBONE
# # # ===============================
# # N = 50  # unfreeze last 50 layers
# # for layer in base_model.layers[:-N]:
# #     layer.trainable = False
# # for layer in base_model.layers[-N:]:
# #     layer.trainable = True

# # model.compile(
# #     optimizer=tf.keras.optimizers.Adam(learning_rate=1e-6),  # very small LR
# #     loss="categorical_crossentropy",
# #     metrics=["accuracy"]
# # )
# # print("🔥 Fine-tuning last", N, "layers of EfficientNetB3...")

# # history_fine = model.fit(
# #     train_ds,
# #     validation_data=val_ds,
# #     epochs=EPOCHS_FINE,
# #     callbacks=callbacks,
# #     class_weight=class_weights
# # )

# # # ===============================
# # # SAVE FINAL MODEL
# # # ===============================
# # model.save("final_dr_model.h5")
# # print("✅ Model saved successfully")
# import os
# import cv2
# import numpy as np
# import tensorflow as tf
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras import layers, models

# # 1. GPU SETUP
# gpus = tf.config.list_physical_devices('GPU')
# if gpus:
#     for gpu in gpus:
#         tf.config.experimental.set_memory_growth(gpu, True)

# # 2. BEN GRAHAM'S PREPROCESSING (The Secret to 80%+)
# def preprocess_ben_graham(img):
#     # Convert to 0-255 scale for CV2
#     img = (img * 255).astype(np.uint8)
#     # Resize and crop to circle (standardized)
#     img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
#     img = cv2.resize(img, (224, 224))
#     # Apply Gaussian Blur and Subtract (High-pass filter)
#     img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0,0), 10), -4, 128)
#     # Return as normalized RGB
#     return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0

# # 3. DATA FOLDER PATH
# DATA_DIR = r'C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\data\train_images'

# # 4. ENHANCED DATA GENERATORS
# # We use the custom preprocessing function here
# datagen = ImageDataGenerator(
#     rescale=1./255,
#     validation_split=0.2,
#     preprocessing_function=preprocess_ben_graham, # <--- CRITICAL
#     horizontal_flip=True,
#     vertical_flip=True,
#     rotation_range=20,
#     zoom_range=0.1
# )

# train_gen = datagen.flow_from_directory(
#     DATA_DIR,
#     target_size=(224, 224),
#     batch_size=16,
#     class_mode='categorical',
#     subset='training'
# )

# val_gen = datagen.flow_from_directory(
#     DATA_DIR,
#     target_size=(224, 224),
#     batch_size=16,
#     class_mode='categorical',
#     subset='validation',
#     shuffle=False
# )

# # 5. THE GRAD-CAM READY MODEL (EfficientNet-B3)
# base_model = tf.keras.applications.EfficientNetB3(weights='imagenet', include_top=False, input_shape=(224,224,3))
# base_model.trainable = False 

# model = tf.keras.Sequential([
#     base_model,
#     layers.GlobalAveragePooling2D(),
#     layers.BatchNormalization(),
#     layers.Dropout(0.5),
#     layers.Dense(5, activation='softmax')
# ])

# # Use a slightly higher learning rate to break the 49% wall
# model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), 
#               loss='categorical_crossentropy', metrics=['accuracy'])

# print("🚀 Step 1: Breaking the 49% wall (Warmup)...")
# model.fit(train_gen, validation_data=val_gen, epochs=5)

# # 6. FULL FINE-TUNING FOR 80%
# print("🚀 Step 2: Full Fine-tuning for M.Tech Thesis...")
# base_model.trainable = True
# # Unfreeze the last 100 layers to allow deep medical feature learning
# for layer in base_model.layers[:-100]:
#     layer.trainable = False

# model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), 
#               loss='categorical_crossentropy', metrics=['accuracy'])

# callbacks = [
#     tf.keras.callbacks.ModelCheckpoint('mtech_best_model.keras', save_best_only=True, monitor='val_accuracy'),
#     tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-7)
# ]

# history = model.fit(train_gen, validation_data=val_gen, epochs=25, callbacks=callbacks)
import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

# 1. GPU CONFIGURATION
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("✅ RTX 3060 is ready.")

# 2. BEN GRAHAM'S PREPROCESSING (The key to 80% accuracy)
def preprocess_ben_graham(img):
    # Standardize image contrast and remove noise
    img = (img * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (224, 224))
    img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0,0), 10), -4, 128)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0

# 3. PATHS & DATA GENERATORS
DATA_DIR = r'C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\data\train_images'

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    preprocessing_function=preprocess_ben_graham,
    horizontal_flip=True,
    vertical_flip=True,
    rotation_range=30,
    zoom_range=0.15
)

train_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# 4. MODEL ARCHITECTURE (Grad-CAM Ready)
base_model = tf.keras.applications.EfficientNetB3(
    weights='imagenet', 
    include_top=False, 
    input_shape=(224, 224, 3)
)

model = tf.keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(5, activation='softmax')
])

# 5. PHASE 1: WARMUP (Base Frozen)
base_model.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

print("🚀 Starting Phase 1: Warmup...")
model.fit(train_gen, validation_data=val_gen, epochs=5)

# 6. PHASE 2: THE FINAL PUSH (Unfreeze & Fine-Tune)
base_model.trainable = True
# Freeze only the first 20 layers to maintain low-level edges
for layer in base_model.layers[:20]:
    layer.trainable = False

# Use Nadam for better gradient descent in medical imaging
model.compile(
    optimizer=tf.keras.optimizers.Nadam(learning_rate=2e-5), 
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

# Learning Rate Scheduler to refine weights near the end
def scheduler(epoch, lr):
    if epoch < 5: return lr
    return lr * tf.math.exp(-0.1)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    'mtech_final_dr_model.keras', 
    save_best_only=True, 
    monitor='val_accuracy'
)

lr_callback = tf.keras.callbacks.LearningRateScheduler(scheduler)

print("🚀 Starting Phase 2: Fine-Tuning...")
history = model.fit(
    train_gen, 
    validation_data=val_gen, 
    epochs=20, 
    callbacks=[checkpoint, lr_callback]
)