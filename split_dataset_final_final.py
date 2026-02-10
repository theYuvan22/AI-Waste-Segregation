import os
import shutil
import random

SOURCE_DIR = "data/garbage classification"
TRAIN_DIR = "data/train"
VAL_DIR = "data/validation"
VAL_SPLIT = 0.2  # 20% validation

# Create train and validation folders
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)

# Loop through class folders
for cls in os.listdir(SOURCE_DIR):
    class_path = os.path.join(SOURCE_DIR, cls)
    if not os.path.isdir(class_path):
        continue

    # Create class folder in train and validation
    train_class_dir = os.path.join(TRAIN_DIR, cls)
    val_class_dir = os.path.join(VAL_DIR, cls)
    os.makedirs(train_class_dir, exist_ok=True)
    os.makedirs(val_class_dir, exist_ok=True)

    # List only images
    images = [f for f in os.listdir(class_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(images)

    val_count = int(len(images) * VAL_SPLIT)
    val_images = images[:val_count]
    train_images = images[val_count:]

    # Copy images
    for img in train_images:
        shutil.copy(os.path.join(class_path, img), os.path.join(train_class_dir, img))
    for img in val_images:
        shutil.copy(os.path.join(class_path, img), os.path.join(val_class_dir, img))

print("✅ Dataset successfully split! Check train/ and validation/")
