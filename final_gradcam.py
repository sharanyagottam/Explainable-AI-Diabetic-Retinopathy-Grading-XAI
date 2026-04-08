# # # import os
# # # import cv2
# # # import numpy as np
# # # import tensorflow as tf
# # # import matplotlib.pyplot as plt

# # # # ---------------- CONFIG ----------------
# # # MODEL_PATH = "DR_FAST_MODEL.keras"
# # # TEST_DIR = "data/test"   # change if your test folder name is different
# # # OUTPUT_DIR = "gradcam_results"

# # # IMG_SIZE = 224
# # # NUM_IMAGES = 20   # how many GradCAM images to generate
# # # CLASS_NAMES = ["0", "1", "2", "3", "4"]

# # # os.makedirs(OUTPUT_DIR, exist_ok=True)

# # # # ---------------- LOAD MODEL ----------------
# # # print("✅ Loading model...")
# # # model = tf.keras.models.load_model(MODEL_PATH)
# # # print("✅ Model loaded successfully!")

# # # # ---------------- FIND LAST CONV LAYER ----------------
# # # # EfficientNetB0 is inside the model as a layer
# # # backbone = model.get_layer("efficientnetb0")

# # # # Automatically find last Conv2D layer inside EfficientNet
# # # last_conv_layer_name = None
# # # for layer in reversed(backbone.layers):
# # #     if isinstance(layer, tf.keras.layers.Conv2D):
# # #         last_conv_layer_name = layer.name
# # #         break

# # # if last_conv_layer_name is None:
# # #     raise ValueError("❌ No Conv2D layer found inside EfficientNetB0!")

# # # print("✅ Last conv layer found:", last_conv_layer_name)

# # # # ---------------- GRADCAM FUNCTION ----------------
# # # def make_gradcam_heatmap(img_array, model, backbone, last_conv_layer_name, pred_index=None):

# # #     last_conv_layer = backbone.get_layer(last_conv_layer_name)

# # #     grad_model = tf.keras.models.Model(
# # #         [model.input],
# # #         [last_conv_layer.output, model.output]
# # #     )

# # #     with tf.GradientTape() as tape:
# # #         conv_outputs, predictions = grad_model(img_array)

# # #         if pred_index is None:
# # #             pred_index = tf.argmax(predictions[0])

# # #         class_channel = predictions[:, pred_index]

# # #     grads = tape.gradient(class_channel, conv_outputs)

# # #     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

# # #     conv_outputs = conv_outputs[0]
# # #     heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
# # #     heatmap = tf.squeeze(heatmap)

# # #     heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)

# # #     return heatmap.numpy()

# # # # ---------------- LOAD TEST IMAGES ----------------
# # # print("📂 Loading test images...")

# # # test_images = []
# # # test_paths = []

# # # for class_name in CLASS_NAMES:
# # #     class_folder = os.path.join(TEST_DIR, class_name)

# # #     if not os.path.exists(class_folder):
# # #         continue

# # #     for file in os.listdir(class_folder):
# # #         if file.lower().endswith((".png", ".jpg", ".jpeg")):
# # #             test_paths.append(os.path.join(class_folder, file))

# # # # Shuffle test images
# # # np.random.shuffle(test_paths)

# # # if len(test_paths) == 0:
# # #     raise ValueError("❌ No images found in test directory. Check TEST_DIR path!")

# # # print(f"✅ Found {len(test_paths)} test images.")

# # # # Limit to NUM_IMAGES
# # # test_paths = test_paths[:NUM_IMAGES]

# # # # ---------------- GENERATE GRADCAM ----------------
# # # print("🎯 Generating GradCAM images...")

# # # for idx, img_path in enumerate(test_paths):
# # #     img = cv2.imread(img_path)

# # #     if img is None:
# # #         print("⚠️ Skipping unreadable image:", img_path)
# # #         continue

# # #     img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

# # #     # EfficientNet expects RGB
# # #     img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

# # #     img_array = np.expand_dims(img_rgb, axis=0)
# # #     img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)

# # #     # Prediction
# # #     preds = model.predict(img_array, verbose=0)
# # #     predicted_class = np.argmax(preds[0])
# # #     confidence = np.max(preds[0])

# # #     # GradCAM Heatmap
# # #     heatmap = make_gradcam_heatmap(img_array, model, backbone, last_conv_layer_name)

# # #     heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
# # #     heatmap = np.uint8(255 * heatmap)

# # #     heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

# # #     superimposed = cv2.addWeighted(img_resized, 0.6, heatmap_color, 0.4, 0)

# # #     save_path = os.path.join(
# # #         OUTPUT_DIR,
# # #         f"gradcam_{idx}_pred{predicted_class}_conf{confidence:.2f}.png"
# # #     )

# # #     cv2.imwrite(save_path, superimposed)

# # #     print(f"✅ Saved: {save_path}")

# # # print(f"\n🎉 DONE! All GradCAM saved inside folder: {OUTPUT_DIR}")
# # import os
# # import cv2
# # import numpy as np
# # import tensorflow as tf
# # import glob

# # MODEL_PATH = "DR_FAST_MODEL.keras"
# # TEST_DIR = "balanced_train_images"
# # OUTPUT_DIR = "gradcam_results"

# # IMG_SIZE = 224
# # NUM_IMAGES = 20

# # os.makedirs(OUTPUT_DIR, exist_ok=True)

# # print("✅ Loading model...")
# # model = tf.keras.models.load_model(MODEL_PATH, compile=False)
# # print("✅ Model loaded successfully!")

# # backbone = model.get_layer("efficientnetb0")
# # print("✅ Backbone found:", backbone.name)

# # LAST_CONV_LAYER = "top_conv"
# # print("✅ Last conv layer found:", LAST_CONV_LAYER)


# # # ===============================
# # # GRADCAM FUNCTION
# # # ===============================
# # def make_gradcam_heatmap(img_tensor, model, backbone, last_conv_layer_name, pred_index=None):

# #     grad_model = tf.keras.models.Model(
# #         inputs=model.inputs,
# #         outputs=[
# #             backbone.get_layer(last_conv_layer_name).output,
# #             model.output
# #         ]
# #     )

# #     with tf.GradientTape() as tape:
# #         conv_outputs, predictions = grad_model(img_tensor, training=False)

# #         if pred_index is None:
# #             pred_index = tf.argmax(predictions[0])

# #         class_channel = predictions[:, pred_index]

# #     grads = tape.gradient(class_channel, conv_outputs)

# #     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

# #     conv_outputs = conv_outputs[0]
# #     heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
# #     heatmap = tf.squeeze(heatmap)

# #     heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)

# #     return heatmap.numpy()


# # # ===============================
# # # LOAD IMAGES RECURSIVELY
# # # ===============================
# # print("📂 Loading images from:", TEST_DIR)

# # image_paths = glob.glob(TEST_DIR + "/**/*.png", recursive=True)
# # image_paths += glob.glob(TEST_DIR + "/**/*.jpg", recursive=True)
# # image_paths += glob.glob(TEST_DIR + "/**/*.jpeg", recursive=True)

# # print("✅ Total images found:", len(image_paths))

# # if len(image_paths) == 0:
# #     raise ValueError("❌ No images found. Check TEST_DIR path!")

# # np.random.shuffle(image_paths)
# # image_paths = image_paths[:NUM_IMAGES]

# # print("🔥 Generating GradCAM images...")

# # for idx, img_path in enumerate(image_paths):

# #     img = cv2.imread(img_path)
# #     if img is None:
# #         continue

# #     img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
# #     img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

# #     # Convert to float32 tensor
# #     img_array = np.expand_dims(img_rgb, axis=0).astype(np.float32)

# #     # EfficientNet preprocess
# #     img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)

# #     # Convert to Tensor
# #     img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)

# #     # Prediction
# #     preds = model(img_tensor, training=False).numpy()
# #     predicted_class = np.argmax(preds[0])
# #     confidence = np.max(preds[0])

# #     # GradCAM Heatmap
# #     heatmap = make_gradcam_heatmap(img_tensor, model, backbone, LAST_CONV_LAYER)

# #     heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
# #     heatmap = np.uint8(255 * heatmap)

# #     heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

# #     superimposed = cv2.addWeighted(img_resized, 0.6, heatmap_color, 0.4, 0)

# #     save_path = os.path.join(
# #         OUTPUT_DIR,
# #         f"gradcam_{idx}_pred{predicted_class}_conf{confidence:.2f}.png"
# #     )

# #     cv2.imwrite(save_path, superimposed)

# #     print(f"✅ Saved: {save_path}")

# # print("\n🎉 DONE! GradCAM saved in:", OUTPUT_DIR)
# import os
# import cv2
# import numpy as np
# import tensorflow as tf
# import matplotlib.cm as cm
# from tqdm import tqdm
# from tensorflow.keras.applications.efficientnet import preprocess_input

# # ===================== SETTINGS =====================
# MODEL_PATH = "DR_FAST_MODEL.keras"
# TEST_DIR = r"data\test_images"
# OUTPUT_DIR = "gradcam_outputs"

# IMG_SIZE = 224
# ALPHA = 0.4
# # ====================================================

# os.makedirs(OUTPUT_DIR, exist_ok=True)

# print("✅ Loading model...")
# model = tf.keras.models.load_model(MODEL_PATH, compile=False)
# print("✅ Model loaded successfully!")

# # ------------------ Find EfficientNet backbone ------------------
# backbone = None
# for layer in model.layers:
#     if "efficientnet" in layer.name.lower():
#         backbone = layer
#         break

# if backbone is None:
#     raise ValueError("❌ No EfficientNet backbone found inside your model!")

# print("✅ Backbone found:", backbone.name)

# # ------------------ Find last conv layer inside backbone ------------------
# last_conv_layer = None
# for layer in reversed(backbone.layers):
#     if isinstance(layer, tf.keras.layers.Conv2D):
#         last_conv_layer = layer
#         break

# if last_conv_layer is None:
#     raise ValueError("❌ No Conv2D layer found inside backbone!")

# LAST_CONV_LAYER_NAME = last_conv_layer.name
# print("✅ Last Conv Layer auto-detected:", LAST_CONV_LAYER_NAME)


# # ===================== PREPROCESS IMAGE =====================
# def preprocess_image(img_path):
#     img = cv2.imread(img_path)

#     if img is None:
#         return None, None

#     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#     img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

#     # Convert to float32
#     img_array = img.astype(np.float32)

#     # EfficientNet preprocessing
#     img_array = preprocess_input(img_array)

#     img_tensor = np.expand_dims(img_array, axis=0)
#     return img_tensor, img


# # ===================== GRADCAM FUNCTION =====================
# def make_gradcam_heatmap(img_tensor, model, backbone, last_conv_layer_name):

#     # Get last conv layer output
#     conv_layer = backbone.get_layer(last_conv_layer_name)

#     # Build grad model properly using model.input
#     grad_model = tf.keras.models.Model(
#         inputs=model.input,
#         outputs=[conv_layer.output, model.output]
#     )

#     img_tensor = tf.convert_to_tensor(img_tensor)

#     with tf.GradientTape() as tape:
#         conv_outputs, predictions = grad_model(img_tensor, training=False)

#         class_index = tf.argmax(predictions[0])
#         loss = predictions[:, class_index]

#     grads = tape.gradient(loss, conv_outputs)

#     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

#     conv_outputs = conv_outputs[0]

#     heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
#     heatmap = tf.squeeze(heatmap)

#     heatmap = tf.maximum(heatmap, 0)
#     heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

#     return heatmap.numpy(), predictions.numpy()


# # ===================== APPLY HEATMAP =====================
# def save_gradcam(original_img, heatmap, save_path):

#     heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
#     heatmap = np.uint8(255 * heatmap)

#     colormap = cm.get_cmap("jet")
#     colored_heatmap = colormap(heatmap)
#     colored_heatmap = np.uint8(colored_heatmap[:, :, :3] * 255)

#     overlay = cv2.addWeighted(original_img, 1 - ALPHA, colored_heatmap, ALPHA, 0)

#     overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
#     cv2.imwrite(save_path, overlay_bgr)


# # ===================== MAIN SCRIPT =====================
# print("📂 Loading test images...")

# image_paths = []
# for root, dirs, files in os.walk(TEST_DIR):
#     for file in files:
#         if file.lower().endswith((".png", ".jpg", ".jpeg")):
#             image_paths.append(os.path.join(root, file))

# if len(image_paths) == 0:
#     raise ValueError("❌ No images found in test directory. Check TEST_DIR path!")

# print(f"✅ Found {len(image_paths)} images.")
# print("🔥 Generating GradCAM images...")

# done, failed = 0, 0

# for img_path in tqdm(image_paths):

#     try:
#         img_tensor, original_img = preprocess_image(img_path)

#         if img_tensor is None:
#             print("⚠️ Skipping corrupted image:", img_path)
#             continue

#         heatmap, preds = make_gradcam_heatmap(img_tensor, model, backbone, LAST_CONV_LAYER_NAME)

#         filename = os.path.basename(img_path)
#         save_path = os.path.join(OUTPUT_DIR, filename)

#         save_gradcam(original_img, heatmap, save_path)
#         done += 1

#     except Exception as e:
#         print("\n❌ Error processing:", img_path)
#         print(e)
#         failed += 1
#         continue


# print("\n==================== DONE ====================")
# print(f"✅ Successfully processed: {done}")
# print(f"❌ Failed: {failed}")
# print(f"📁 Output saved in: {OUTPUT_DIR}")
# print("==============================================")
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.applications.efficientnet import preprocess_input

# =========================
# CONFIG
# =========================
PROJECT_DIR = r"C:\Users\shara\OneDrive\Documents\Desktop\DR_Project"
IMAGE_ROOT = os.path.join(PROJECT_DIR, "balanced_train_images")  # folder has 0,1,2,3,4
MODEL_PATH = os.path.join(PROJECT_DIR, "DR_FAST_MODEL.keras")    # your trained model
SAVE_DIR = os.path.join(PROJECT_DIR, "gradcam_results")

IMG_SIZE = 224
os.makedirs(SAVE_DIR, exist_ok=True)

print("✅ Model Path:", MODEL_PATH)
print("✅ Image Root:", IMAGE_ROOT)
print("✅ Save Dir:", SAVE_DIR)

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# =========================
# FIND LAST CONV LAYER AUTOMATICALLY
# =========================
last_conv_layer_name = None

for layer in reversed(model.layers):
    try:
        if len(layer.output.shape) == 4:
            last_conv_layer_name = layer.name
            break
    except:
        continue

if last_conv_layer_name is None:
    raise ValueError("❌ Could not find a Conv layer automatically!")

print("✅ Last Conv Layer Found:", last_conv_layer_name)

# =========================
# GRADCAM FUNCTION
# =========================
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, class_index):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-10)

    return heatmap.numpy(), predictions.numpy()


# =========================
# APPLY HEATMAP ON IMAGE
# =========================
def save_gradcam(original_img, heatmap, save_path):
    heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)

    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed_img = cv2.addWeighted(original_img, 0.6, heatmap_color, 0.4, 0)

    cv2.imwrite(save_path, superimposed_img)


# =========================
# GET ONE IMAGE FROM EACH CLASS (0–4)
# =========================
def get_one_image_from_each_class(image_root):
    images = {}
    for cls in range(5):
        class_folder = os.path.join(image_root, str(cls))

        if not os.path.exists(class_folder):
            print(f"❌ Missing folder: {class_folder}")
            continue

        files = [f for f in os.listdir(class_folder)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]

        if len(files) == 0:
            print(f"❌ No images inside: {class_folder}")
            continue

        images[cls] = os.path.join(class_folder, files[0])

    return images


# =========================
# MAIN PROCESS
# =========================
class_images = get_one_image_from_each_class(IMAGE_ROOT)

if len(class_images) == 0:
    raise ValueError("❌ No images found in any class folder!")

print("\n✅ Found sample images:")
for cls, path in class_images.items():
    print(f"Class {cls}: {path}")


# =========================
# GENERATE GRADCAM FOR EACH CLASS 0–4
# =========================
for target_class in range(5):

    if target_class not in class_images:
        print(f"⚠️ Skipping class {target_class} (no image found)")
        continue

    img_path = class_images[target_class]
    print(f"\n🎯 Processing Class {target_class} image: {img_path}")

    img = cv2.imread(img_path)

    if img is None:
        print("❌ Image could not be read:", img_path)
        continue

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img_array = np.expand_dims(img_rgb.astype(np.float32), axis=0)
    img_array = preprocess_input(img_array)

    heatmap, preds = make_gradcam_heatmap(img_array, model, last_conv_layer_name, target_class)

    predicted_class = np.argmax(preds[0])
    confidence = preds[0][predicted_class]

    print(f"✅ Model Prediction: {predicted_class}  Confidence: {confidence:.4f}")

    save_path = os.path.join(SAVE_DIR, f"class_{target_class}_gradcam.png")

    save_gradcam(img, heatmap, save_path)

    print(f"✅ Saved: {save_path}")


print("\n🎉 DONE! GradCAM generated for class 0–4 images.")
print("📂 Check folder:", SAVE_DIR)
