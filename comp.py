import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. SET PATHS
MODEL_PATH = r'C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\mtech_best_model.keras'
DATA_DIR = r'C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\data\train_images'

# 2. RELOAD THE DATA (Must match your training settings)
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# 3. LOAD THE SAVED MODEL
print("🔄 Loading model... this might take a minute.")
model = tf.keras.models.load_model(MODEL_PATH)

# 4. RUN THE EVALUATION
def check_progress(model, val_gen):
    print("🧠 Predicting classes...")
    val_gen.reset()
    y_pred = model.predict(val_gen)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = val_gen.classes
    
    # Build Matrix
    cm = confusion_matrix(y_true, y_pred_classes)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Mild', 'Mod', 'Sev', 'Prolif'],
                yticklabels=['Normal', 'Mild', 'Mod', 'Sev', 'Prolif'])
    plt.xlabel('Predicted Stage')
    plt.ylabel('Actual Stage')
    plt.title('M.Tech Project: DR Confusion Matrix')
    plt.show()

    print("\n--- Classification Report ---")
    print(classification_report(y_true, y_pred_classes, 
                                target_names=['Normal', 'Mild', 'Mod', 'Sev', 'Prolif']))

check_progress(model, val_gen)