import os, random, shutil

src = "cs2_training_images"  # your raw screenshots
dst = "cs2_dataset/images"

train_dir = os.path.join(dst, "train")
val_dir = os.path.join(dst, "val")

os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

images = [f for f in os.listdir(src) if f.endswith(('.png', '.jpg'))]
random.shuffle(images)

split_idx = int(0.8 * len(images))
train_files = images[:split_idx]
val_files = images[split_idx:]

for f in train_files:
    shutil.copy(os.path.join(src, f), os.path.join(train_dir, f))

for f in val_files:
    shutil.copy(os.path.join(src, f), os.path.join(val_dir, f))
