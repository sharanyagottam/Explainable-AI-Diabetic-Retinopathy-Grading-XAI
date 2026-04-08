import tensorflow as tf

model = tf.keras.models.load_model("DR_FAST_MODEL.keras", compile=False)
model.save("DR_FAST_MODEL.h5")

print("✅ Converted model saved as DR_FAST_MODEL.h5")
