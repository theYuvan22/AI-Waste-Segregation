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

for cls in classes:
    src_class_path = os.path.join(SOURCE_DIR, cls)
    train_class_path = os.path.join(TRAIN_DIR, cls)
    val_class_path = os.path.join(VAL_DIR, cls)

    os.makedirs(train_class_path, exist_ok=True)
    os.makedirs(val_class_path, exist_ok=True)

    images = [f for f in os.listdir(src_class_path) if f.lower().endswith((".jpg",".jpeg",".png"))]
    random.shuffle(images)

    val_count = int(len(images) * VAL_SPLIT)
    val_images = images[:val_count]
    train_images = images[val_count:]

    # Copy images to train
    for img in train_images:
        shutil.copy(os.path.join(src_class_path, img), os.path.join(train_class_path, img))
    # Copy images to validation
    for img in val_images:
        shutil.copy(os.path.join(src_class_path, img), os.path.join(val_class_path, img))

print("✅ Dataset successfully split into train/validation!")
