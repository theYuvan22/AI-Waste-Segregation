import os
import shutil
import random

SOURCE_DIR = "data/garbage classification"
TRAIN_DIR = "data/train"
VAL_DIR = "data/validation"

VAL_SPLIT = 0.2   # 20% validation

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

# Create class folders inside train and validation
classes = [d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))]

for cls in classes:
    ensure_dir(os.path.join(TRAIN_DIR, cls))
    ensure_dir(os.path.join(VAL_DIR, cls))

# Move files
for cls in classes:
    images = [
        f for f in os.listdir(os.path.join(SOURCE_DIR, cls))
        if f.lower().endswith((".jpg", ".png", ".jpeg"))
    ]

    random.shuffle(images)

    val_count = int(len(images) * VAL_SPLIT)

    val_images = images[:val_count]
    train_images = images[val_count:]

    for img in train_images:
        shutil.copy(
            os.path.join(SOURCE_DIR, cls, img),
            os.path.join(TRAIN_DIR, cls, img)
        )

    for img in val_images:
        shutil.copy(
            os.path.join(SOURCE_DIR, cls, img),
            os.path.join(VAL_DIR, cls, img)
        )

print("Dataset split complete!")
