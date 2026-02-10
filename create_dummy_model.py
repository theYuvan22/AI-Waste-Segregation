from tensorflow import keras
import os

MODEL_DIR = 'model'
MODEL_PATH = os.path.join(MODEL_DIR, 'model.h5')

if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

model = keras.Sequential([
    keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    keras.layers.MaxPooling2D(2,2),
    keras.layers.Flatten(),
    keras.layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.save(MODEL_PATH)
print(f"Dummy model saved at {MODEL_PATH}")
