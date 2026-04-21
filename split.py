import os
import shutil
import random

# ===== CONFIG =====
SOURCE_DIR = r"C:\Users\S Duraimurugan\Pictures\detect\test"
DEST_DIR = r"C:\Users\S Duraimurugan\Pictures\detect\data_split"

TRAIN_RATIO = 0.6

# ==================

classes = ["fake", "real"]

for cls in classes:
    src_folder = os.path.join(SOURCE_DIR, cls)

    images = os.listdir(src_folder)
    random.shuffle(images)

    split_idx = int(len(images) * TRAIN_RATIO)

    train_images = images[:split_idx]
    test_images = images[split_idx:]

    # Create folders
    train_dest = os.path.join(DEST_DIR, "train", cls)
    test_dest = os.path.join(DEST_DIR, "test", cls)

    os.makedirs(train_dest, exist_ok=True)
    os.makedirs(test_dest, exist_ok=True)

    # Copy train images
    for img in train_images:
        shutil.copy(os.path.join(src_folder, img),
                    os.path.join(train_dest, img))

    # Copy test images
    for img in test_images:
        shutil.copy(os.path.join(src_folder, img),
                    os.path.join(test_dest, img))

    print(f"{cls}: {len(train_images)} train, {len(test_images)} test")

print("✅ Dataset split complete!")