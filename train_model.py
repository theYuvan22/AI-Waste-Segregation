import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 50
MODEL_DIR = 'model'
MODEL_NAME = 'model.h5'
DATA_DIR = 'data'  # Should contain train/ and validation/

NUM_CLASSES = 6  # cardboard, glass, metal, paper, plastic, trash

def build_model():
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE,3)),
        MaxPooling2D(2,2),
        Dropout(0.25),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Dropout(0.25),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax')  # 6 classes
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train_and_save():
    if not os.path.exists(DATA_DIR):
        print("Data folder not found!")
        return

    train_gen = ImageDataGenerator(
        rescale=1./255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True
    )

    val_gen = ImageDataGenerator(rescale=1./255)

    train_data = train_gen.flow_from_directory(
        os.path.join(DATA_DIR,'train'),
        target_size=(IMG_SIZE,IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical'  # for multi-class
    )

    val_data = val_gen.flow_from_directory(
        os.path.join(DATA_DIR,'validation'),
        target_size=(IMG_SIZE,IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )

    model = build_model()
    model.summary()

    model.fit(
        train_data,
        steps_per_epoch=train_data.samples//BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=val_data,
        validation_steps=val_data.samples//BATCH_SIZE
    )

    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
    model.save(os.path.join(MODEL_DIR, MODEL_NAME))
    print(f"Model saved at {os.path.join(MODEL_DIR, MODEL_NAME)}")

if __name__=='__main__':
    train_and_save()
