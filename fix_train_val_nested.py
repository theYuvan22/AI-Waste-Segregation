import os
import shutil

# Paths
TRAIN_DIR = "data/train/garbage classification"
VAL_DIR = "data/validation/garbage classification"

NEW_TRAIN_DIR = "data/train"
NEW_VAL_DIR = "data/validation"

def move_nested_classes(src_dir, dest_dir):
    if not os.path.exists(src_dir):
        print(f"{src_dir} not found")
        return
    for item in os.listdir(src_dir):
        src_path = os.path.join(src_dir, item)
        dest_path = os.path.join(dest_dir, item)
        # Only move folders
        if os.path.isdir(src_path):
            if os.path.exists(dest_path):
                print(f"{dest_path} already exists, skipping...")
            else:
                shutil.move(src_path, dest_dir)
    # remove empty folder
    if os.path.exists(src_dir):
        shutil.rmtree(src_dir)

# Move train
move_nested_classes(TRAIN_DIR, NEW_TRAIN_DIR)
# Move validation
move_nested_classes(VAL_DIR, NEW_VAL_DIR)

print("Nested train and validation folders fixed!")
