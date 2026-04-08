# # import os
# # import cv2
# # import numpy as np
# # import tensorflow as tf
# # from tensorflow.keras import layers, models, optimizers
# # from tensorflow.keras.preprocessing.image import ImageDataGenerator
# # from sklearn.utils import class_weight
# # from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score
# # import matplotlib.pyplot as plt
# # import seaborn as sns

# # # --- 1. GPU & STABILITY CONFIG ---
# # os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# # gpus = tf.config.list_physical_devices('GPU')
# # if gpus:
# #     for gpu in gpus:
# #         tf.config.experimental.set_memory_growth(gpu, True)

# # # --- 2. PREPROCESSING (Native B3 Resolution) ---
# # def ultra_res_preprocessing(img):
# #     img = (img * 255).astype(np.uint8)
# #     # Surgical Crop to remove black borders
# #     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
# #     mask = gray > 8
# #     if np.any(mask):
# #         img = img[np.ix_(mask.any(1), mask.any(0))]
    
# #     img = cv2.resize(img, (300, 300)) 
# #     # CLAHE + Ben Graham's for vessel enhancement
# #     lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
# #     l, a, b = cv2.split(lab)
# #     clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
# #     img = cv2.merge((clahe.apply(l), a, b))
# #     img = cv2.cvtColor(img, cv2.COLOR_LAB2RGB)
# #     img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0,0), 10), -4, 128)
# #     return img.astype('float32') / 255.0

# # # --- 3. DATA GENERATORS ---
# # BASE_DIR = r'C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\data\train_images'

# # datagen = ImageDataGenerator(
# #     validation_split=0.15,
# #     preprocessing_function=ultra_res_preprocessing,
# #     horizontal_flip=True,
# #     vertical_flip=True,
# #     rotation_range=90
# # )

# # train_gen = datagen.flow_from_directory(BASE_DIR, target_size=(300, 300), batch_size=8, subset='training', class_mode='categorical')
# # val_gen = datagen.flow_from_directory(BASE_DIR, target_size=(300, 300), batch_size=8, subset='validation', class_mode='categorical', shuffle=False)

# # # --- 4. MODEL ARCHITECTURE (EfficientNet-B3) ---
# # def build_model():
# #     base_model = tf.keras.applications.EfficientNetB3(weights='imagenet', include_top=False, input_shape=(300,300,3))
# #     model = models.Sequential([
# #         base_model,
# #         layers.GlobalAveragePooling2D(),
# #         layers.BatchNormalization(),
# #         layers.Dropout(0.4),
# #         layers.Dense(5, activation='softmax')
# #     ])
    
# #     model.compile(optimizer=optimizers.Nadam(learning_rate=1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
# #     return model

# # model = build_model()

# # # --- 5. TRAINING PHASE ---
# # class_weights = class_weight.compute_class_weight(class_weight='balanced', classes=np.unique(train_gen.classes), y=train_gen.classes)
# # weights_dict = dict(enumerate(class_weights))

# # callbacks = [
# #     tf.keras.callbacks.ModelCheckpoint('mtech_final_dr_model.keras', save_best_only=True, monitor='val_accuracy'),
# #     tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2),
# #     tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
# # ]

# # print("🚀 Starting Training (Targeting 70.88%+)...")
# # model.fit(train_gen, validation_data=val_gen, epochs=25, class_weight=weights_dict, callbacks=callbacks)

# # # --- 6. GRAD-CAM VISUALIZATION PHASE ---
# # print("🧠 Initializing Grad-CAM Explainability...")
# # # Wake up the model for gradient calculation
# # model.predict(np.zeros((1, 300, 300, 3)), verbose=0)

# # inner_model = model.get_layer('efficientnetb3')
# # target_layer_name = 'top_conv'

# # def generate_gradcam(main_model, inner_model, img_array, layer_name):
# #     grad_model = tf.keras.models.Model([main_model.inputs], [inner_model.get_layer(layer_name).output, main_model.output])
# #     with tf.GradientTape() as tape:
# #         conv_outputs, predictions = grad_model(img_array)
# #         loss = predictions[:, tf.argmax(predictions[0])]
    
# #     grads = tape.gradient(loss, conv_outputs)
# #     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
# #     heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
# #     heatmap = tf.squeeze(heatmap)
# #     heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
# #     return heatmap.numpy()

# # # Plotting Grad-CAM for all 5 classes
# # classes = ['0', '1', '2', '3', '4']
# # labels = ['Normal', 'Mild', 'Moderate', 'Severe', 'Proliferative']
# # fig, axes = plt.subplots(5, 2, figsize=(10, 25))

# # for i, cls in enumerate(classes):
# #     cls_path = os.path.join(BASE_DIR, cls)
# #     img_name = os.listdir(cls_path)[0]
# #     img_path = os.path.join(cls_path, img_name)
    
# #     # Process image for display
# #     img_orig = cv2.imread(img_path)
# #     img_orig = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
# #     img_res = cv2.resize(img_orig, (300, 300))
# #     img_input = np.expand_dims(img_res, axis=0) / 255.0
    
# #     heatmap = generate_gradcam(model, inner_model, img_input, target_layer_name)
    
# #     # Overlay logic
# #     heatmap_res = cv2.resize(heatmap, (300, 300))
# #     heatmap_res = np.uint8(255 * heatmap_res)
# #     jet_heatmap = plt.get_cmap("jet")(np.arange(256))[:, :3]
# #     jet_heatmap = np.uint8(jet_heatmap[heatmap_res] * 255)
# #     overlay = cv2.addWeighted(img_res, 0.6, jet_heatmap, 0.4, 0)
    
# #     axes[i, 0].imshow(img_res)
# #     axes[i, 0].set_title(f"Class {cls}: {labels[i]}")
# #     axes[i, 1].imshow(overlay)
# #     axes[i, 1].set_title("Grad-CAM (Attention Map)")
# #     for ax in axes[i]: ax.axis('off')

# # plt.tight_layout()
# # plt.savefig('final_thesis_results.png')
# # plt.show()

# # # --- 7. FINAL EVALUATION ---
# # val_gen.reset()
# # y_pred_raw = model.predict(val_gen)
# # y_pred = np.argmax(y_pred_raw, axis=1)
# # y_true = val_gen.classes
# # print(f"🎯 Final Quadratic Weighted Kappa: {cohen_kappa_score(y_true, y_pred, weights='quadratic'):.4f}")
# # print(classification_report(y_true, y_pred, target_names=labels))
# # # grad + 70.88 acc

# import torch
# import torch.nn as nn
# from pytorch_grad_cam import GradCAM
# from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
# from pytorch_grad_cam.utils.image import show_cam_on_image
# import cv2
# import numpy as np
# from PIL import Image
# from torchvision import transforms

# # 1. SETUP MODEL (Must match the architecture in best2.py)
# from your_model_file import YourModelClass  # Import your actual class
# model = YourModelClass()
# model.load_state_dict(torch.load('path/to/best2_weights.pth')) # Path to your 70.88% weights
# model.eval()

# # 2. SELECT TARGET LAYER
# # For ResNet: model.layer4[-1] 
# # For VGG: model.features[-1]
# # For Custom CNN: The very last Conv2d layer
# target_layers = [model.conv_last] 

# # 3. PREPROCESS IMAGE
# def preprocess(img_path):
#     img = Image.open(img_path).convert('RGB')
#     transform = transforms.Compose([
#         transforms.Resize((224, 224)),
#         transforms.ToTensor(),
#     ])
#     tensor = transform(img).unsqueeze(0)
#     return img, tensor

# rgb_img_pil, input_tensor = preprocess('test_image.jpg')
# rgb_img = np.float32(rgb_img_pil.resize((224, 224))) / 255

# # 4. GENERATE GRAD-CAM
# cam = GradCAM(model=model, target_layers=target_layers)
# # Targets can be None (uses highest prediction) or a specific class index
# grayscale_cam = cam(input_tensor=input_tensor, targets=None)
# grayscale_cam = grayscale_cam[0, :]

# # 5. OVERLAY & SAVE
# visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
# cv2.imwrite('gradcam_result.jpg', visualization[:, :, ::-1]) # Save as BGR for OpenCV
# print("Grad-CAM saved as gradcam_result.jpg")
import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# ==========================================================
# 1. CONFIGURATION (CHECK THESE PATHS!)
# ==========================================================
# Use 'best_model.h5' or 'best_85_model.keras' - check your sidebar!
MODEL_PATH = r'C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\best_model.h5'
IMG_PATH = r'C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\data\train_images\0af234a5d3f2.png' # Replace with a real image name
SAVE_PATH = 'gradcam_result.jpg'
IMG_SIZE = (300, 300) # Matches your EfficientNetB3 setup

# ==========================================================
# 2. GRAD-CAM CORE ALGORITHM
# ==========================================================
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    # Create a model that maps input image to the activations of the last conv layer
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    # Compute the gradient of the top predicted class for the input image
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    # This is the gradient of the output neuron wrt the output feature map
    grads = tape.gradient(class_channel, last_conv_layer_output)

    # This is a vector where each entry is the mean intensity of the gradient over a specific feature map channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # We multiply each channel in the feature map array by "how important this channel is"
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # For visualization, we normalize the heatmap between 0 & 1
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# ==========================================================
# 3. EXECUTION
# ==========================================================
if not os.path.exists(MODEL_PATH):
    print(f"❌ Error: Model not found at {MODEL_PATH}")
else:
    print("🧠 Loading Model...")
    model = load_model(MODEL_PATH)
    
    # EfficientNetB3 standard last conv layer is 'top_activation'
    # If this fails, use model.summary() to find the name of the last Conv layer
    last_conv_layer_name = "top_activation"

    # Preprocess the image
    img = tf.keras.utils.load_img(IMG_PATH, target_size=IMG_SIZE)
    img_array = tf.keras.utils.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Generate heatmap
    print("🔥 Generating Grad-CAM heatmap...")
    heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

    # Superimpose the heatmap onto original image
    img_cv2 = cv2.imread(IMG_PATH)
    img_cv2 = cv2.resize(img_cv2, IMG_SIZE)
    
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE[1], IMG_SIZE[0]))
    heatmap_resized = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    
    superimposed_img = heatmap_colored * 0.4 + img_cv2
    cv2.imwrite(SAVE_PATH, superimposed_img)

    print(f"✅ Success! View the result here: {os.path.abspath(SAVE_PATH)}")
    
    # Show it in a window
    plt.imshow(cv2.cvtColor(superimposed_img.astype('uint8'), cv2.COLOR_BGR2RGB))
    plt.title("Grad-CAM Eye Visualization")
    plt.axis('off')
    plt.show()