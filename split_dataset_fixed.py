import os
import shutil
import random

SOURCE_DIR = "data/garbage classification"
TRAIN_DIR = "data/train"
VAL_DIR = "data/validation"
VAL_SPLIT = 0.2   # 20% validation

# Create train/val folders
for dir_path in [TRAIN_DIR, VAL_DIR]:
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

# List all class folders
classes = [d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))]

# Create class folders inside train/val
for cls in classes:
    os.makedirs(os.path.join(TRAIN_DIR, cls), exist_ok=True)
    os.makedirs(os.path.join(VAL_DIR, cls), exist_ok=True)

# Copy images to train/val
for cls in classes:
    class_path = os.path.join(SOURCE_DIR, cls)
    images = [f for f in os.listdir(class_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(images)
    val_count = int(len(images) * VAL_SPLIT)
    val_images = images[:val_count]
    train_images = images[val_count:]

    for img in train_images:
        shutil.copy(os.path.join(class_path, img), os.path.join(TRAIN_DIR, cls, img))
    for img in val_images:
        shutil.copy(os.path.join(class_path, img), os.path.join(VAL_DIR, cls, img))

print("Dataset split into train/validation successfully!")
